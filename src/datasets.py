import csv
import glob
import logging
import os
from concurrent.futures import ThreadPoolExecutor

import blosc2
import numpy as np
import pytorch_lightning as L
import torch
from pytorch_lightning.utilities import rank_zero_only
from torch.utils.data import DataLoader, Dataset, get_worker_info

log = logging.getLogger(__name__)

_MODEL_DAY_SHAPE = (1440, 600, 3)  # minutes x samples per minute (10 Hz) x axes
_DAY_SUFFIXES = ('.npy', '.b2nd')  # NumPy days, or lossless Blosc2 days from prepare_accelerometry.py --compress


def read_day(path, out=None):
    """Read one (1440, 600, 3) float32 day file (.npy or .b2nd), into out when given.

    out must be a C-contiguous (1440, 600, 3) float32 array, e.g. a row of a batch buffer. Blosc2 days are
    decompressed straight into it, with one thread (DataLoader workers already decode in parallel).
    """
    path = os.fspath(path)
    if path.endswith('.b2nd'):
        day = blosc2.open(path, mode='r', dparams=blosc2.DParams(nthreads=1))
    else:
        day = np.load(path, mmap_mode='r', allow_pickle=False)
    # A Blosc2 file that is not an NDArray has no dtype or shape.
    dtype, shape = getattr(day, 'dtype', None), getattr(day, 'shape', None)
    if dtype != np.float32 or shape != _MODEL_DAY_SHAPE:
        raise ValueError(f'Unexpected day array {path}: expected float32 {_MODEL_DAY_SHAPE}, got {dtype} {shape}')
    if out is None:
        out = np.empty(_MODEL_DAY_SHAPE, np.float32)
    if isinstance(day, np.ndarray):
        np.copyto(out, day)
    else:
        day.get_slice_numpy(out, ((0, 0, 0), _MODEL_DAY_SHAPE))
    return out


def read_wear(path):
    """Read one day's wear mask (worn samples per minute, uint16): a wear_<i>.npy, or the mask inside a .b2nd day."""
    path = os.fspath(path)
    if path.endswith('.b2nd'):
        day = blosc2.open(path, mode='r')  # keep a reference: its metadata is readable only while the file is open
        return np.asarray(day.vlmeta['wear'])
    return np.load(path, allow_pickle=False)


def _allocate_collation_buffer(shape):
    """Allocate a float32 batch buffer, using shared memory when called inside a worker."""
    prototype = torch.empty((), dtype=torch.float32)
    if get_worker_info() is None:
        return torch.empty(shape, dtype=torch.float32)
    elements = int(np.prod(shape, dtype=np.int64))
    storage = prototype._typed_storage()._new_shared(elements, device=torch.device('cpu'))
    return prototype.new(storage).resize_(shape)


def collate_day_samples(samples):
    """Load day files into a dict of (days, 1440, 600, 3) data and participant/day indices."""
    output = _allocate_collation_buffer((len(samples), *_MODEL_DAY_SHAPE))
    output_array = output.numpy()
    for row, (_, _, day_path) in enumerate(samples):
        read_day(day_path, output_array[row])
    return {
        'data': output,
        'participant_index': torch.tensor([sample[0] for sample in samples]),
        'day_id': torch.tensor([sample[1] for sample in samples]),
    }


def _worn_day_files(directory, min_wear_hours):
    """Names of the day files that wear_duration.csv (from prepare_accelerometry.py) lists as worn long enough."""
    with open(os.path.join(directory, 'wear_duration.csv'), newline='') as handle:
        return {row['output_file'] for row in csv.DictReader(handle)
                if row['output_file'] and float(row['wear_seconds']) >= min_wear_hours * 3600}


class DayDataset(Dataset):
    """Index (participant_index, day_id, path) samples in data_root/participant/day_N.npy (or .b2nd).

    data_root may also be a list of such folders, e.g. two cohorts for pretraining; their participants are pooled.
    With min_wear_hours > 0, only days worn at least that long are kept (the released model used 22 hours);
    min_days_per_participant then counts those days.
    """

    def __init__(self, data_root, min_days_per_participant=1, min_wear_hours=0):
        roots = [data_root] if isinstance(data_root, (str, os.PathLike)) else data_root
        self.data_roots = [os.path.abspath(root) for root in roots]
        self.samples = []
        self.participant_ids = []
        self.day_counts = []

        days_by_dir = {}
        for root in self.data_roots:
            for path in glob.iglob(os.path.join(root, '*', 'day_*')):
                name, suffix = os.path.splitext(os.path.basename(path))
                day_id = name[len('day_'):]
                if suffix in _DAY_SUFFIXES and day_id.isdigit():  # skips stray names such as day_3_old.npy
                    days_by_dir.setdefault(os.path.dirname(path), []).append((int(day_id), path))

        if not days_by_dir:
            raise ValueError(f'No day files found in {", ".join(self.data_roots)}')
        if min_wear_hours > 0:
            with ThreadPoolExecutor(16) as pool:  # one small file per participant: bound by storage latency
                worn = pool.map(_worn_day_files, days_by_dir, [min_wear_hours] * len(days_by_dir))
                days_by_dir = {
                    directory: [(day_id, path) for day_id, path in days if os.path.basename(path) in names]
                    for (directory, days), names in zip(days_by_dir.items(), worn)
                }

        directories = sorted(
            directory for directory, days in days_by_dir.items() if len(days) >= min_days_per_participant
        )
        for index, directory in enumerate(directories):
            days = [(index, day_id, path) for day_id, path in sorted(days_by_dir[directory])]
            if len({day_id for _, day_id, _ in days}) < len(days):  # would be sampled twice
                raise ValueError(f'{directory} has a day saved both as .npy and as .b2nd; keep one of them')
            self.participant_ids.append(os.path.basename(directory))
            self.day_counts.append(len(days))
            self.samples.extend(days)

        if rank_zero_only.rank == 0:  # once, not per DDP process
            for root in self.data_roots:
                counts = [count for directory, count in zip(directories, self.day_counts)
                          if os.path.dirname(directory) == root]
                log.info('%s: %d participants, %d days worn >= %g h', root, len(counts), sum(counts), min_wear_hours)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class DayPairDataset(Dataset):
    """Participants as samples: each yields two distinct days of that participant, drawn at random."""

    def __init__(self, days):
        self.days = days
        self.first_days = np.cumsum([0] + days.day_counts[:-1])  # each participant's first index in days.samples

    def __len__(self):
        return len(self.days.day_counts)

    def __getitem__(self, index):
        pair = np.random.choice(self.days.day_counts[index], size=2, replace=False)
        return [self.days.samples[self.first_days[index] + day] for day in pair]

    @staticmethod
    def collate(pairs):
        """Collate (day, day) pairs into rows 2i and 2i + 1."""
        return collate_day_samples([day for pair in pairs for day in pair])


class SensoriDataModule(L.LightningDataModule):
    """Day-pair training loader and per-day embedding loaders.

    train_data.batch_size counts participants per rank: batches hold 2 x batch_size days, with rows 2i and 2i + 1
    belonging to one participant. test_data.batch_size counts days per rank.
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.data_train = None
        self.data_val = None

    def setup(self, stage):
        unset = [name for name, root in self.cfg.test_data.datasets.items() if root is None]
        if stage == 'fit' and self.cfg.train_data.data_path is None:
            unset.insert(0, 'train_data.data_path')
        if unset:
            raise ValueError(f'No data folder for {unset}: set their data_path in data_registry '
                             '(config/local/paths.yaml or the command line).')
        if stage == 'fit' and self.data_train is None:
            root = self.cfg.train_data.data_path
            # Two worn days per participant, for one pair.
            days = DayDataset(root, min_days_per_participant=2, min_wear_hours=self.cfg.min_wear_hours)
            if not days.samples:
                raise ValueError(f'No participant in {root} has at least 2 days.')
            self.data_train = DayPairDataset(days)

        if self.data_val is None:
            roots = self.cfg.test_data.datasets.values()
            self.data_val = [DayDataset(root, min_wear_hours=self.cfg.min_wear_hours) for root in roots]

    def train_dataloader(self):
        workers = self.cfg.train_data.num_workers
        # Under DDP, Lightning replaces the shuffle with a DistributedSampler that shards participants.
        return DataLoader(
            self.data_train,
            batch_size=self.cfg.train_data.batch_size,
            shuffle=True,
            collate_fn=DayPairDataset.collate,
            drop_last=True,
            num_workers=workers,
            persistent_workers=workers > 0,
            # Batches each worker keeps ready (PyTorch's default is 2); each holds 2 x batch_size days.
            prefetch_factor=self.cfg.train_data.get('prefetch_factor', 2) if workers > 0 else None,
            pin_memory=torch.cuda.is_available(),
        )

    def val_dataloader(self):
        return [
            DataLoader(
                dataset,
                batch_size=self.cfg.test_data.batch_size,
                collate_fn=collate_day_samples,
                num_workers=self.cfg.test_data.num_workers,
                pin_memory=torch.cuda.is_available(),
            )
            for dataset in self.data_val
        ]

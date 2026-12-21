"""HAR embedding extraction: hand-crafted features, MOMENT, Chronos-2, UniMTS, NormWear, BioPM, HARNet-30, Sensori.

As a library, extract_embeddings() serves the HAR tutorial. As a script, from the repository root, on dataset
folders made by prepare_all_datasets.py (X.npy, Y.npy, pid.npy):

  python -m eval_activity_recognition.extract_features sensori datasets/PAMAP2 datasets/WISDM \
      --output-root embeddings

Sensori downloads sensori_pretrained.pt from https://huggingface.co/light156/Sensori unless --checkpoint names a local
file. MOMENT, Chronos-2, UniMTS, NormWear and BioPM come from their own packages or repositories; each function says
how to install them. UniMTS and NormWear also need --checkpoint, their pretrained weights (CHECKPOINT_SOURCES).
Embeddings are saved as <output_root>/<method>/<dataset folder name>.npy.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.signal as signal
import scipy.stats as stats
import torch
import torch.nn.functional as F
from scipy.interpolate import interp1d
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm


# Copied from actipy.processing.butterfilt (https://github.com/OxWearables/actipy).
# fmt: off
def butterfilt(x, cutoffs, fs, order=8, axis=0):
    """ Butterworth filter. """
    nyq = 0.5 * fs
    if isinstance(cutoffs, tuple):
        hicut, lowcut = cutoffs
        if hicut > 0:
            if lowcut is not None:
                btype = 'bandpass'
                Wn = (hicut / nyq, lowcut / nyq)
            else:
                btype = 'highpass'
                Wn = hicut / nyq
        else:
            btype = 'lowpass'
            Wn = lowcut / nyq
    else:
        btype = 'lowpass'
        Wn = cutoffs / nyq
    sos = signal.butter(order, Wn, btype=btype, analog=False, output='sos')
    y = signal.sosfiltfilt(sos, x, axis=axis)
    y = y.astype(x.dtype, copy=False)

    return y
# fmt: on


def _load_10hz(data_dir: str) -> np.ndarray:
    path = os.path.join(data_dir, 'X.npy')
    x = np.load(path, mmap_mode='r')
    if x.ndim != 3 or x.shape[2] != 3:
        raise ValueError(f'Expected shape [N, T, 3], got {tuple(x.shape)}')

    original_hz = x.shape[1] // 60
    step = original_hz // 10
    out = np.empty((len(x), 600, 3), dtype=np.float32)
    for start in tqdm(range(0, len(x), 1024), desc='5 Hz low-pass -> 10 Hz', leave=False):
        batch = np.asarray(x[start : start + 1024], dtype=np.float32)
        batch = butterfilt(batch, 5, fs=original_hz, order=8, axis=1)
        out[start : start + len(batch)] = batch[:, ::step, :][:, :600]
    return out


def _save_npy(arr, out_dir, dataset_basename):
    os.makedirs(out_dir, exist_ok=True)
    save_path = os.path.join(out_dir, f'{dataset_basename}.npy')
    np.save(save_path, arr)
    print(f'  Saved {arr.shape} → {save_path}')
    return save_path


def _handcraft_features(xyz, sample_rate: int) -> dict:
    feats = {}
    feats['xMean'], feats['yMean'], feats['zMean'] = np.mean(xyz, axis=0)
    feats['xStd'], feats['yStd'], feats['zStd'] = np.std(xyz, axis=0)
    feats['xRange'], feats['yRange'], feats['zRange'] = np.ptp(xyz, axis=0)
    x, y, z = xyz.T
    with np.errstate(divide='ignore', invalid='ignore'):
        feats['xyCorr'] = np.nan_to_num(np.corrcoef(x, y)[0, 1])
        feats['yzCorr'] = np.nan_to_num(np.corrcoef(y, z)[0, 1])
        feats['zxCorr'] = np.nan_to_num(np.corrcoef(z, x)[0, 1])
    m = np.linalg.norm(xyz, axis=1)
    feats['mean'] = np.mean(m)
    feats['std'] = np.std(m)
    feats['range'] = np.ptp(m)
    feats['mad'] = stats.median_abs_deviation(m)
    feats['enmomean'] = np.mean(np.abs(m - 1))
    if feats['std'] > 0.01:
        feats['skew'] = np.nan_to_num(stats.skew(m))
        feats['kurt'] = np.nan_to_num(stats.kurtosis(m))
    else:
        feats['skew'] = feats['kurt'] = 0
    nperseg = min(3 * sample_rate, len(m))
    noverlap = min(2 * sample_rate, len(m) - 1)
    _, powers = signal.welch(m, fs=sample_rate, nperseg=nperseg, noverlap=noverlap, detrend=False, average='median')
    with np.errstate(divide='ignore', invalid='ignore'):
        feats['pentropy'] = np.nan_to_num(stats.entropy(powers + 1e-16))
    freqs, powers = signal.welch(
        m, fs=sample_rate, nperseg=nperseg, noverlap=noverlap, detrend='constant', average='median'
    )
    peaks, _ = signal.find_peaks(powers)
    if len(peaks) >= 2:
        peak_ranks = np.argsort(powers[peaks])[::-1]
        feats['f1'] = freqs[peaks[peak_ranks[0]]]
        feats['f2'] = freqs[peaks[peak_ranks[1]]]
    elif len(peaks) == 1:
        feats['f1'] = feats['f2'] = freqs[peaks[0]]
    else:
        feats['f1'] = feats['f2'] = 0
    return feats


def extract_handcrafted(data_dir, out_dir, dataset_basename):
    """No additional model dependency is required."""
    x = _load_10hz(data_dir)
    rows = [_handcraft_features(x[i], 10) for i in tqdm(range(len(x)), desc=f'handcrafted {dataset_basename}')]
    feats = pd.DataFrame(rows).to_numpy(dtype=np.float32)
    _save_npy(feats, out_dir, dataset_basename)


class _HARDataset(Dataset):
    def __init__(self, x: np.ndarray):
        self.x = x.astype(np.float32, copy=False)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return torch.from_numpy(self.x[idx])


def extract_moment(
    data_dir: str,
    out_dir: str,
    dataset_basename: str,
    device,
):
    """Requires the optional ``momentfm`` package."""
    try:
        from momentfm import MOMENTPipeline
    except ImportError as exc:
        raise ImportError(
            'MOMENT extraction requires momentfm. Install it from the official repository:\n'
            '  pip install git+https://github.com/moment-timeseries-foundation-model/moment.git'
        ) from exc

    x = _load_10hz(data_dir)
    model = MOMENTPipeline.from_pretrained('AutonLab/MOMENT-1-large', model_kwargs={'task_name': 'embedding'})
    model.init()
    model = model.to(device)
    model.eval()

    dataloader = DataLoader(_HARDataset(x), batch_size=32, shuffle=False, num_workers=0)
    split_lengths = (304, 296)
    weights = torch.tensor(split_lengths, device=device).view(1, 2, 1) / 600
    all_emb = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f'{dataset_basename} | moment', leave=False):
            inputs, masks = [], []
            for segment in torch.split(batch, split_lengths, dim=1):
                segment = segment.to(device).permute(0, 2, 1)
                pad = 512 - segment.shape[-1]
                inputs.append(F.pad(segment, (pad, 0)))
                masks.append(F.pad(torch.ones(len(segment), segment.shape[-1], device=device), (pad, 0)))
            batch_x = torch.stack(inputs, dim=1).flatten(0, 1)
            input_mask = torch.stack(masks, dim=1).flatten(0, 1)

            embeddings = model(x_enc=batch_x, input_mask=input_mask).embeddings
            embeddings = embeddings.reshape(len(batch), len(split_lengths), -1)
            embeddings = (embeddings * weights).sum(dim=1)
            all_emb.append(embeddings.cpu().numpy())

    emb = np.concatenate(all_emb, axis=0).astype(np.float32, copy=False)
    print(f'  [moment] Extracted {emb.shape} embeddings for {dataset_basename}')
    _save_npy(emb, out_dir, dataset_basename)


def _biopm_subwindows(args):
    """BioPM's official preprocessing of one 60-s window: its 10-s windows with a 5-s step."""
    from biopm.preprocessing import bandpass_filter, lowpass_filter, resample_to_target_fs, windowize_and_extract

    window, index, rate, cfg = args
    time = np.arange(len(window)) / rate
    # The window index is the label, so that every 10-s window can be traced back to its 60-s window.
    acc, time, labels = resample_to_target_fs(time, np.asarray(window, dtype=np.float64), np.full(len(window), index),
                                              cfg.target_fs)
    filtered = bandpass_filter(acc, cfg.low_f1, cfg.high_f1, cfg.target_fs, order=cfg.order)
    gravity = lowpass_filter(acc, cfg.low_f1, cfg.target_fs, order=cfg.order)
    return windowize_and_extract(acc, filtered, gravity, time, labels, cfg)


def extract_biopm(data_dir, out_dir, dataset_basename, device, workers=16, batch_size=512):
    """BioPM with its official preprocessing and feature extraction (Prithvitarale/biopm), on its 10-s inputs.

    Each 60-s window (in g) is resampled to 30 Hz and filtered as BioPM's preprocessing does with a recording, then
    cut into 10-s windows with a 5-s step (scripts/preprocess_mhealth.py: window_sec 10, slide_sec 5, pad_size 192);
    a 10-s window without movement elements is dropped, as there. Each 10-s window is encoded with the 50%-masking
    checkpoint and per-axis pooling (1,023 features), and the features of a 60-s window's 10-s windows are averaged.
    Participants are processed one at a time, through BioPM's HDF5 files in a temporary folder.
    """
    import tempfile
    from multiprocessing import get_context

    try:
        from biopm import extract_features as biopm_features
        from biopm.preprocessing import PreprocessConfig, save_subject_h5
    except ImportError as exc:
        raise ImportError(
            'BioPM extraction requires biopm, installed from its official repository. Install it editable, as BioPM '
            'loads the checkpoints shipped in the repository:\n'
            '  git clone https://github.com/Prithvitarale/biopm.git && pip install -e biopm'
        ) from exc

    x = np.load(os.path.join(data_dir, 'X.npy'), mmap_mode='r')  # (N, 60 * rate, 3), g
    pid = np.load(os.path.join(data_dir, 'pid.npy'), allow_pickle=True)
    rate = x.shape[1] // 60
    cfg = PreprocessConfig(ori_fs=rate, target_fs=30, window_sec=10, slide_sec=5, pad_size=192)
    total = np.zeros((len(x), 1023), dtype=np.float64)
    count = np.zeros(len(x), dtype=np.int64)
    device = str(device)
    with get_context('spawn').Pool(workers) as pool:
        for subject in tqdm(np.unique(pid), desc=f'{dataset_basename} | biopm participants', leave=False):
            indices = np.flatnonzero(pid == subject)
            parts = pool.map(_biopm_subwindows, [(x[i], i, rate, cfg) for i in indices], chunksize=8)
            parts = [part for part in parts if len(part[3])]
            if not parts:
                continue
            raw, x_acc, gravity, labels = (np.concatenate(values) for values in zip(*parts))
            with tempfile.TemporaryDirectory() as folder:
                save_subject_h5(folder, subject, raw, x_acc, gravity, labels)
                features, windows, _ = biopm_features(folder, masking_rate=0.5, per_axis=True, batch_size=batch_size,
                                                      device=device, show_progress=False)
            np.add.at(total, windows, features)
            np.add.at(count, windows, 1)

    missing = int((count == 0).sum())
    if missing:
        print(f'  [biopm] {missing} of {len(x)} windows have no 10-s window with movement elements: NaN')
    emb = (total / np.maximum(count, 1)[:, None]).astype(np.float32)
    emb[count == 0] = np.nan
    print(f'  [biopm] 10-s windows per 60-s window: median {int(np.median(count))}, min {count.min()}')
    _save_npy(emb, out_dir, dataset_basename)


def extract_chronos2(
    data_dir: str,
    out_dir: str,
    dataset_basename: str,
    device,
):
    """Requires the optional ``chronos-forecasting`` package."""
    try:
        from chronos import Chronos2Pipeline
    except ImportError as exc:
        raise ImportError(
            'Chronos-2 extraction requires chronos-forecasting:\n  pip install chronos-forecasting'
        ) from exc

    device = torch.device(device)
    x = _load_10hz(data_dir)
    model = Chronos2Pipeline.from_pretrained(
        'amazon/chronos-2',
        device_map=str(device),
        dtype=torch.bfloat16 if device.type == 'cuda' else torch.float32,
    )

    all_emb = []
    for start in tqdm(
        range(0, len(x), 1024),
        desc=f'{dataset_basename} | chronos2',
        leave=False,
    ):
        batch = np.asarray(x[start : start + 1024]).transpose(0, 2, 1)
        states, _ = model.embed(batch, batch_size=768)

        # Each state is [3 axes, context patches + REG + masked output patch, 768].
        # Retain only observed-signal patches, then average over time and axes.
        pooled = torch.stack([state[:, :-2].float().mean(dim=(0, 1)) for state in states])
        all_emb.append(pooled.numpy())

    emb = np.concatenate(all_emb, axis=0).astype(np.float32, copy=False)
    _save_npy(emb, out_dir, dataset_basename)


def extract_normwear(data_dir, out_dir, dataset_basename, checkpoint, device, batch_size=32):
    """NormWear encoder at 65 Hz on its 6-s inputs: the [CLS] tokens of the three axes, averaged over the window.

    Each 60-s window (in g, without further preprocessing) is resampled to 65 Hz with resampy (its default Kaiser
    filter), as in the benchmark of Brauer et al. (AI4HealthUOL/movement-fm-benchmarking), and cut into ten 6-s
    segments of 390 samples. Each segment is encoded (optimized CWT); the [CLS] tokens of the three axes are
    concatenated (3 x 768) and averaged over the ten segments: a 2,304-dimensional embedding.
    """
    try:
        import resampy
        from NormWear.main_model import NormWearModel  # the NormWear repository, imported as a package
    except ImportError as exc:
        raise ImportError(
            'NormWear extraction requires resampy and the official NormWear repository, imported as the package '
            'NormWear as in its README (put the folder that contains the clone on PYTHONPATH):\n'
            '  pip install resampy\n'
            '  git clone https://github.com/Mobile-Sensing-and-UbiComp-Laboratory/NormWear.git\n'
            '  export PYTHONPATH=$PWD:$PYTHONPATH'
        ) from exc

    model = NormWearModel(weight_path=str(checkpoint), optimized_cwt=True).to(device).eval()

    x = np.load(os.path.join(data_dir, 'X.npy'), mmap_mode='r')  # (N, 60 * rate, 3), g
    rate = x.shape[1] // 60
    all_emb = []
    with torch.no_grad():
        for start in tqdm(range(0, len(x), batch_size), desc=f'{dataset_basename} | normwear', leave=False):
            batch = np.asarray(x[start : start + batch_size], dtype=np.float64)
            batch = resampy.resample(batch, rate, 65, axis=1)[:, : 60 * 65]  # (B, 3900, 3), the whole window at once
            segments = batch.reshape(len(batch), 10, 6 * 65, 3).transpose(0, 1, 3, 2).reshape(-1, 3, 6 * 65)
            segments = torch.from_numpy(np.ascontiguousarray(segments, dtype=np.float32))  # (10B, 3, 390)
            tokens = model.get_embedding(segments, sampling_rate=65, device=device)  # (10B, 3, P, 768)
            cls = tokens[:, :, 0].flatten(1).reshape(len(batch), -1, 3 * 768)
            all_emb.append(cls.mean(dim=1).float().cpu().numpy())

    emb = np.concatenate(all_emb, axis=0).astype(np.float32, copy=False)
    _save_npy(emb, out_dir, dataset_basename)


def extract_unimts(data_dir, out_dir, dataset_basename, checkpoint, device, batch_size=256):
    """UniMTS motion encoder, as in its evaluation pipeline: 20 Hz, m/s^2, 10-s inputs on one wrist joint.

    Each 60-s window is resampled to 20 Hz as a whole (FFT, scipy.signal.resample), cut into six 10-s segments of 200
    samples, and the encoder outputs of the six are averaged: a 512-dimensional embedding per window.
    """
    # UniMTS joints: 21 is the right wrist, 17 the left wrist. Left wrist: all of RealWorld and PAMAP2 subject 108;
    # every other recording is taken as the right wrist (from the dataset documentation, or the dominant hand when only
    # that is reported).
    left_wrist = {'RealWorld': None, 'PAMAP2': {108}}  # None: every participant
    standard_gravity = 9.80665  # m/s^2 per g

    try:
        from model import ST_GCN_18  # model.py of the UniMTS repository
    except ImportError as exc:
        raise ImportError(
            'UniMTS extraction requires its official repository on PYTHONPATH:\n'
            '  git lfs install && git clone https://huggingface.co/xiyuanz/UniMTS\n'
            '  export PYTHONPATH=$PWD/UniMTS:$PYTHONPATH'
        ) from exc

    encoder = ST_GCN_18(in_channels=3)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    encoder.load_state_dict({name.removeprefix('acc.'): value for name, value in state.items()
                             if name.startswith('acc.')})
    encoder = encoder.to(device).eval()

    x = np.load(os.path.join(data_dir, 'X.npy'), mmap_mode='r')  # (N, 60 * rate, 3), g
    pid = np.load(os.path.join(data_dir, 'pid.npy'), allow_pickle=True)
    left = left_wrist.get(dataset_basename, set())
    joint = torch.tensor([17 if left is None or p in left else 21 for p in pid])

    all_emb = []
    with torch.inference_mode():
        for start in tqdm(range(0, len(x), batch_size), desc=f'{dataset_basename} | unimts', leave=False):
            batch = signal.resample(np.asarray(x[start : start + batch_size]) * standard_gravity, 60 * 20, axis=1)
            segments = torch.zeros(len(batch), 6, 200, 22, 3)
            segments[torch.arange(len(batch)), :, :, joint[start : start + len(batch)]] = (
                torch.from_numpy(batch.astype(np.float32)).reshape(len(batch), 6, 200, 3))
            inputs = segments.flatten(0, 1).permute(0, 3, 1, 2).unsqueeze(-1).to(device)  # (6B, 3, 200, 22, 1)
            outputs = encoder(inputs).reshape(len(batch), 6, -1)
            all_emb.append(outputs.mean(dim=1).float().cpu().numpy())

    emb = np.concatenate(all_emb, axis=0).astype(np.float32, copy=False)
    _save_npy(emb, out_dir, dataset_basename)


def extract_harnet30(
    data_dir: str,
    out_dir: str,
    dataset_basename: str,
    device,
):
    """Requires network access for the Torch Hub model download."""
    x = np.load(os.path.join(data_dir, 'X.npy'), mmap_mode='r')
    if x.ndim != 3 or x.shape[2] != 3:
        raise ValueError(f'Expected shape [N, T, 3], got {tuple(x.shape)}')

    t_orig = np.linspace(0, 1, x.shape[1], endpoint=True)
    t_new = np.linspace(0, 1, 1800, endpoint=True)

    model = torch.hub.load('OxWearables/ssl-wearables', 'harnet30', pretrained=True, trust_repo=True)
    model = model.to(device).eval()

    all_emb = []
    with torch.no_grad():
        for start in tqdm(
            range(0, len(x), 256),
            desc=f'{dataset_basename} | linear resize -> harnet30',
            leave=False,
        ):
            end = min(start + 256, len(x))
            batch = interp1d(
                t_orig,
                x[start:end],
                kind='linear',
                axis=1,
                assume_sorted=True,
            )(t_new)
            batch = torch.from_numpy(np.asarray(batch, dtype=np.float32))
            batch = batch.permute(0, 2, 1).to(device)
            embeddings = model.feature_extractor(batch).mean(dim=-1)
            all_emb.append(embeddings.cpu().numpy())

    emb = np.concatenate(all_emb, axis=0).astype(np.float32, copy=False)
    _save_npy(emb, out_dir, dataset_basename)


def extract_sensori(
    data_dir,
    out_dir,
    dataset_basename,
    model,
    device,
    batch_size,
) -> None:
    """Requires a loaded Sensori model."""
    device = torch.device(device)
    model = model.to(device).eval()
    dataloader = DataLoader(_HARDataset(_load_10hz(data_dir)), batch_size=batch_size, shuffle=False, num_workers=0)

    embeddings = []
    with torch.inference_mode():
        for batch in tqdm(dataloader, desc='Sensori embeddings', leave=False):
            output = model(batch.unsqueeze(1).to(device), output='1min')
            if output.ndim == 3 and output.shape[1] == 1:
                output = output.squeeze(1)
            embeddings.append(output.float().cpu().numpy())
    _save_npy(np.concatenate(embeddings, axis=0), out_dir, dataset_basename)


# Methods whose pretrained weights must be passed as --checkpoint, and where to get them. Sensori's default weights
# are downloaded by load_sensori.
CHECKPOINT_SOURCES = {
    'unimts': 'checkpoint/UniMTS.pth in the UniMTS repository (https://huggingface.co/xiyuanz/UniMTS)',
    'normwear': 'normwear_pretrain_ckpt.pth of the NormWear release '
                '(https://github.com/Mobile-Sensing-and-UbiComp-Laboratory/NormWear/releases/tag/v1.0.0-alpha)',
}


def extract_embeddings(
    method,
    dataset_paths,
    output_root,
    *,
    checkpoint=None,
    device=None,
    batch_size=256,
) -> dict[str, Path]:
    """Dispatch to the selected extraction method.

    ``checkpoint`` is required for unimts and normwear. For sensori it is optional: None downloads
    sensori_pretrained.pt from Hugging Face.
    """

    output_dir = Path(output_root).expanduser() / method
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    output_paths = {name: output_dir / f'{name}.npy' for name in dataset_paths}

    if method in CHECKPOINT_SOURCES and checkpoint is None:
        raise ValueError(f'{method} needs --checkpoint, the path to {CHECKPOINT_SOURCES[method]}.')
    if method == 'sensori':
        from sensori.model import load_sensori

        model = load_sensori(checkpoint, device)

    for dataset_name in dataset_paths:
        data_dir = dataset_paths[dataset_name]
        if method == 'sensori':
            extract_sensori(data_dir, output_dir, dataset_name, model, device, batch_size)
        elif method == 'handcrafted':
            extract_handcrafted(data_dir, output_dir, dataset_name)
        elif method == 'moment':
            extract_moment(data_dir, output_dir, dataset_name, device)
        elif method == 'biopm':
            extract_biopm(data_dir, output_dir, dataset_name, device)
        elif method == 'chronos2':
            extract_chronos2(data_dir, output_dir, dataset_name, device)
        elif method == 'unimts':
            extract_unimts(data_dir, output_dir, dataset_name, checkpoint, device, batch_size)
        elif method == 'normwear':
            extract_normwear(data_dir, output_dir, dataset_name, checkpoint, device)
        elif method == 'harnet30':
            extract_harnet30(data_dir, output_dir, dataset_name, device)
        else:
            raise ValueError(f'Unknown extraction method {method!r}')

    return output_paths


def main(argv=None):
    parser = argparse.ArgumentParser(description='Extract HAR embeddings with one method.')
    methods = ['sensori', 'handcrafted', 'moment', 'chronos2', 'unimts', 'normwear', 'biopm', 'harnet30']
    parser.add_argument('method', choices=methods)
    parser.add_argument('data_dirs', nargs='+', type=Path, help='Prepared dataset folders, e.g. <data_root>/PAMAP2.')
    parser.add_argument('--output-root', type=Path, required=True, help='Embeddings go to <output_root>/<method>/.')
    parser.add_argument('--checkpoint', help='Pretrained weights; required for unimts and normwear. Sensori '
                        'defaults to sensori_pretrained.pt from Hugging Face.')
    parser.add_argument('--batch-size', type=int, default=256, help='Windows per batch (Sensori, UniMTS; default 256).')
    args = parser.parse_args(argv)
    torch.set_float32_matmul_precision('high')
    extract_embeddings(
        args.method, {path.name: path for path in args.data_dirs}, args.output_root,
        checkpoint=args.checkpoint, batch_size=args.batch_size,
    )


if __name__ == '__main__':
    main()

"""Day loading: the day index and min_wear_hours, lossless Blosc2 days with their wear masks, training workers."""

from unittest.mock import Mock

import blosc2
import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from preprocessing import prepare_accelerometry
from sensori.datasets import DayDataset, SensoriDataModule, collate_day_samples, read_day, read_wear


def participant(root, name, wear_hours):
    folder = root / name
    folder.mkdir()
    files = [f'day_{index}.b2nd' for index in range(len(wear_hours))]
    for file in files:
        (folder / file).touch()  # the index reads names only
    # As prepare_accelerometry.py writes it: partial days are listed without an output file.
    pd.DataFrame({
        'time': ['2020-01-01'] * (len(files) + 1),
        'wear_seconds': [hours * 3600 for hours in wear_hours] + [3600.0],
        'complete_day': [True] * len(files) + [False],
        'output_file': files + [''],
    }).to_csv(folder / 'wear_duration.csv', index=False)


def test_days_below_min_wear_hours_are_dropped_before_counting_days(tmp_path):
    participant(tmp_path, 'a', [24, 21.9, 22])
    participant(tmp_path, 'b', [23, 10])

    assert DayDataset(tmp_path).day_counts == [3, 2]
    worn = DayDataset(tmp_path, min_wear_hours=22)
    assert worn.participant_ids == ['a', 'b'] and worn.day_counts == [2, 1]
    assert [day_id for _, day_id, _ in worn.samples] == [0, 2, 0]  # 22 h exactly is kept
    paired = DayDataset(tmp_path, min_days_per_participant=2, min_wear_hours=22)
    assert paired.participant_ids == ['a'] and [index for index, _, _ in paired.samples] == [0, 0]


def test_min_wear_hours_needs_wear_duration_csv(tmp_path):
    (tmp_path / 'a').mkdir()
    (tmp_path / 'a' / 'day_0.b2nd').touch()

    assert len(DayDataset(tmp_path)) == 1
    with pytest.raises(FileNotFoundError, match='wear_duration.csv'):
        DayDataset(tmp_path, min_wear_hours=22)


def test_list_of_roots_pools_participants(tmp_path):
    ukb, ckb = tmp_path / 'ukb', tmp_path / 'ckb'
    ukb.mkdir(), ckb.mkdir()
    participant(ukb, '1001', [24, 23])
    participant(ckb, 'AX3_1', [22, 10, 23])

    pooled = DayDataset([ukb, str(ckb)], min_days_per_participant=2, min_wear_hours=22)
    assert pooled.participant_ids == ['AX3_1', '1001'] and pooled.day_counts == [2, 2]
    assert DayDataset(ukb).day_counts == [2]  # a single folder works as before


@pytest.mark.parametrize('workers', [0, 2])
def test_training_workers_persist_across_epochs(workers):
    module = SensoriDataModule(OmegaConf.create({'train_data': {'batch_size': 2, 'num_workers': workers}}))
    module.data_train = list(range(6))
    loader = module.train_dataloader()
    assert loader.persistent_workers == (workers > 0)


def synthetic_day(seed, shape=(1440, 600, 3)):
    day = np.random.default_rng(seed).normal(0, 0.5, shape).astype(np.float32)
    day.reshape(-1)[0] = -0.0  # bit-exact, not just equal
    return day


def same_bits(a, b):
    return a.shape == b.shape and np.array_equal(a.view(np.uint32), b.view(np.uint32))


def synthetic_wear(off_minutes):
    wear = np.full(1440, 600, dtype=np.uint16)
    wear[:off_minutes] = 0
    return wear


def test_compressed_day_and_wear_round_trip_is_bit_exact(tmp_path):
    day, wear = synthetic_day(0), synthetic_wear(360)
    path = tmp_path / 'day_0.b2nd'
    prepare_accelerometry._atomic_write(path, day, wear)

    assert [p.name for p in tmp_path.iterdir()] == ['day_0.b2nd']  # no temporary file left
    assert path.stat().st_size < day.nbytes
    assert same_bits(read_day(path), day)
    out = np.empty((1440, 600, 3), np.float32)
    assert read_day(str(path), out) is out and same_bits(out, day)
    stored = read_wear(path)
    assert stored.dtype == np.uint16 and np.array_equal(stored, wear)
    prepare_accelerometry._atomic_write(tmp_path / 'wear_0.npy', wear)
    assert np.array_equal(read_wear(tmp_path / 'wear_0.npy'), wear)  # the uncompressed layout


def preprocessed_two_days():
    days = np.stack([synthetic_day(1), synthetic_day(2)])
    return prepare_accelerometry.Preprocessed(
        days=days,
        wear=np.stack([synthetic_wear(0), synthetic_wear(360)]),
        summary=pd.DataFrame({
            'output_file': ['day_0.npy', '', 'day_2.npy'],
            'wear_file': ['wear_0.npy', '', 'wear_2.npy'],
        }),
        info={'participant_eligibility': 1, 'days_written': 2, 'script_version': prepare_accelerometry.SCRIPT_VERSION},
    )


def test_cli_compress_writes_one_file_per_day_with_its_wear_mask(tmp_path, monkeypatch):
    data = preprocessed_two_days()
    days = data.days
    # Exercise the real file-writing path; only raw signal processing is mocked.
    monkeypatch.setattr(prepare_accelerometry, 'preprocess', Mock(return_value=data))
    source = tmp_path / 'p01.csv'
    source.write_text('time,x,y,z\n')

    assert prepare_accelerometry.main(['--file', str(source), '--output', str(tmp_path / 'out'), '--compress']) == 0

    output = tmp_path / 'out' / 'p01'
    assert sorted(p.name for p in output.iterdir()) == ['day_0.b2nd', 'day_2.b2nd', 'info.json', 'wear_duration.csv']
    summary = pd.read_csv(output / 'wear_duration.csv', keep_default_na=False)
    assert summary['output_file'].tolist() == ['day_0.b2nd', '', 'day_2.b2nd']
    assert summary['wear_file'].tolist() == ['day_0.b2nd', '', 'day_2.b2nd']
    for index, day, wear in zip((0, 2), days, data.wear, strict=True):
        assert same_bits(read_day(output / f'day_{index}.b2nd'), day)
        assert np.array_equal(read_wear(output / f'day_{index}.b2nd'), wear)
    assert data.summary['output_file'].tolist() == ['day_0.npy', '', 'day_2.npy']  # preprocess() result unchanged
    assert data.summary['wear_file'].tolist() == ['wear_0.npy', '', 'wear_2.npy']


def test_loader_reads_npy_and_b2nd_days(tmp_path):
    days = {(participant, index): synthetic_day(seed)
            for seed, (participant, index) in enumerate([('a', 0), ('a', 1), ('b', 0), ('b', 2)], start=3)}
    for (participant, index), day in days.items():
        (tmp_path / participant).mkdir(exist_ok=True)
        suffix = '.b2nd' if index % 2 == 0 else '.npy'
        prepare_accelerometry._atomic_write(tmp_path / participant / f'day_{index}{suffix}', day)
    (tmp_path / 'a' / 'wear_0.npy').write_bytes(b'not a day')  # not indexed

    dataset = DayDataset(tmp_path)
    batch = collate_day_samples([dataset[i] for i in range(len(dataset))])

    assert dataset.participant_ids == ['a', 'b'] and dataset.day_counts == [2, 2]
    assert batch['participant_index'].tolist() == [0, 0, 1, 1]
    assert batch['day_id'].tolist() == [0, 1, 0, 2]
    assert same_bits(batch['data'].numpy(), np.stack(list(days.values())))


def test_day_saved_in_both_formats_is_rejected(tmp_path):
    (tmp_path / 'a').mkdir()
    for suffix in ('.npy', '.b2nd'):
        prepare_accelerometry._atomic_write(tmp_path / 'a' / f'day_0{suffix}', synthetic_day(7))

    with pytest.raises(ValueError, match='both as .npy and as .b2nd'):
        DayDataset(tmp_path)


def test_day_that_is_not_a_float32_1440_600_3_array_is_rejected(tmp_path):
    wrong_dtype = tmp_path / 'day_0.b2nd'
    blosc2.asarray(np.zeros((1440, 600, 3), np.float64), urlpath=str(wrong_dtype), mode='w')
    frame = tmp_path / 'day_1.b2nd'  # a Blosc2 frame, not an NDArray
    blosc2.save_array(synthetic_day(8), str(frame), mode='w')
    earlier_b2nd, earlier_npy = tmp_path / 'day_2.b2nd', tmp_path / 'day_3.npy'  # earlier parser's (2880, 300, 3)
    prepare_accelerometry._atomic_write(earlier_b2nd, synthetic_day(9, (2880, 300, 3)), synthetic_wear(0))
    prepare_accelerometry._atomic_write(earlier_npy, synthetic_day(9, (2880, 300, 3)))

    for path in (wrong_dtype, frame, earlier_b2nd, earlier_npy):
        with pytest.raises(ValueError, match='Unexpected day array'):
            read_day(path)


def test_sharded_layout_is_not_indexed(tmp_path):
    (tmp_path / 'p_000' / 'a').mkdir(parents=True)
    prepare_accelerometry._atomic_write(tmp_path / 'p_000' / 'a' / 'day_0.npy', synthetic_day(10))

    with pytest.raises(ValueError, match='No day files found'):
        DayDataset(tmp_path)

"""Test the NHANES helper without network access: participant list, downloads, archive preprocessing, CLI."""

import io
import json
import tarfile
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from preprocessing import prepare_accelerometry
from preprocessing import prepare_accelerometry_nhanes as nhanes

EID = 62161
HOURS = {  # hourly CDC files, named by start time and stored in time order; the last lacks a trailing newline
    '2000-01-03-21-00-00-000': 'HEADER_TIMESTAMP,X,Y,Z\n2000-01-03 21:00:00.000,0.1,0.2,0.3\n'
                               '2000-01-03 21:00:00.013,0.2,0.3,0.4\n',
    '2000-01-03-22-00-00-000': 'HEADER_TIMESTAMP,X,Y,Z\n2000-01-03 22:00:00.000,0.3,0.4,0.5\n',
    '2000-01-03-23-00-00-000': 'HEADER_TIMESTAMP,X,Y,Z\n2000-01-03 23:00:00.000,0.5,0.6,0.7',
}
COMBINED = pd.DataFrame({  # the hours in time order, each file's header dropped
    'time': ['2000-01-03 21:00:00.000', '2000-01-03 21:00:00.013', '2000-01-03 22:00:00.000',
             '2000-01-03 23:00:00.000'],
    'x': [0.1, 0.2, 0.3, 0.5], 'y': [0.2, 0.3, 0.4, 0.6], 'z': [0.3, 0.4, 0.5, 0.7],
})
LISTINGS = {  # as the CDC server lists them, plus entries that are not participant archives
    'https://ftp.cdc.gov/pub/pax_g/': '<A HREF="/pub/">[To Parent Directory]</A><br>'
                                      '<A HREF="/pub/pax_g/62161.tar.bz2">62161.tar.bz2</A><br>'
                                      '<A HREF="/pub/pax_g/62163.tar.bz2">62163.tar.bz2</A><br>',
    'https://ftp.cdc.gov/pub/pax_h/': '<a href="/pub/pax_h/73557.tar.bz2">73557.tar.bz2</a>'
                                      '<a href="/pub/pax_h/readme.txt">readme.txt</a>',
}


def write_archive(path, firmware=('1x5x0',) * len(HOURS), hours=tuple(HOURS)):
    """A small CDC-style archive: a log file to skip, then the hourly acceleration CSVs in the given order."""
    members = {'./99999_Logs.csv': 'log\n'}
    members |= {f'./GT3XPLUS-AccelerationCalibrated-{version}.NEO1G17466234.{hour}-P0000.sensor.csv': HOURS[hour]
                for version, hour in zip(firmware, hours)}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, 'w:bz2') as archive:
        for name, text in members.items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return Path(path)


def preprocessed(eligible):
    count = int(eligible)
    return prepare_accelerometry.Preprocessed(
        days=np.zeros((count, 1440, 600, 3), dtype=np.float32),
        wear=np.full((count, 1440), 600, dtype=np.uint16),
        # One row per date, as from the real parser; a day that is not written has empty file names.
        summary=pd.DataFrame({'output_file': ['day_1.npy' if eligible else ''],
                              'wear_file': ['wear_1.npy' if eligible else '']}),
        info={'participant_eligibility': count, 'days_written': count,
              'script_version': prepare_accelerometry.SCRIPT_VERSION},
    )


@pytest.fixture
def cdc(monkeypatch):
    """Fake CDC server: folder listings, and archive downloads that record their URLs."""
    monkeypatch.setattr(nhanes, 'urlopen', lambda url: io.BytesIO(LISTINGS[url].encode()))
    download = Mock(side_effect=lambda url, path: write_archive(path))
    monkeypatch.setattr(nhanes, 'urlretrieve', download)
    return download


def test_participants_are_read_from_the_cdc_folder_listings(cdc):
    assert nhanes.participants() == [(62161, '2011-2012'), (62163, '2011-2012'), (73557, '2013-2014')]


def test_listing_without_archives_is_an_error(monkeypatch):
    monkeypatch.setattr(nhanes, 'urlopen', lambda url: io.BytesIO(b'<html>Service unavailable</html>'))

    with pytest.raises(RuntimeError, match='no participant archives found in https://ftp.cdc.gov/pub/pax_g/'):
        nhanes.participants()


def test_download_skips_complete_archives(tmp_path, cdc):
    existing = write_archive(tmp_path / '62163.tar.bz2')
    before = existing.read_bytes()

    paths = nhanes.download_archives(tmp_path)

    assert paths == [tmp_path / f'{eid}.tar.bz2' for eid in (62161, 62163, 73557)]
    assert {call.args[0] for call in cdc.call_args_list} == {  # downloaded in parallel, so in any order
        'https://ftp.cdc.gov/pub/pax_g/62161.tar.bz2', 'https://ftp.cdc.gov/pub/pax_h/73557.tar.bz2'
    }
    assert existing.read_bytes() == before
    assert sorted(path.name for path in tmp_path.iterdir()) == ['62161.tar.bz2', '62163.tar.bz2', '73557.tar.bz2']


def test_download_of_chosen_participants_only(tmp_path, cdc):
    assert nhanes.download_archives(tmp_path, [(73557, '2013-2014')]) == [tmp_path / '73557.tar.bz2']
    assert cdc.call_count == 1


def test_interrupted_download_leaves_no_file_to_reuse_and_others_finish(tmp_path, monkeypatch):
    def download(url, path):
        if url.endswith(f'/{EID}.tar.bz2'):
            Path(path).write_bytes(b'first half of an archive')
            raise OSError('connection reset')
        write_archive(path)

    monkeypatch.setattr(nhanes, 'urlretrieve', download)

    with pytest.raises(OSError, match='connection reset'):
        nhanes.download_archives(tmp_path, [(EID, '2011-2012'), (73557, '2013-2014')])

    assert [path.name for path in tmp_path.iterdir()] == ['73557.tar.bz2']


@pytest.mark.parametrize(('name', 'cycle', 'compress', 'empty_folder', 'eligible'), [  # every pair of the three flags
    ('71916.tar.bz2', '2011-2012', False, False, True),  # last 2011-2012 SEQN
    ('73557.tar.bz2', '2013-2014', True, True, True),  # first 2013-2014 SEQN
    ('99999.tar.bz2', None, False, True, False),  # outside both cycles
    ('renamed.tar.bz2', None, True, False, False),
])
def test_archive_becomes_days_with_cycle_and_firmware_in_info(
    tmp_path, monkeypatch, name, cycle, compress, empty_folder, eligible
):
    archive = write_archive(tmp_path / 'archives' / name)
    downloaded = archive.read_bytes()
    output_root = tmp_path / 'processed'
    output = output_root / name[: -len('.tar.bz2')]  # named after the file, as prepare_accelerometry.py does
    if empty_folder:
        output.mkdir(parents=True)
    data = preprocessed(eligible)
    seen = {}

    # only raw signal processing is mocked; the real parser writes the files
    def preprocess(path, rate, stdtol_min, correct_raw):
        seen['csv'], seen['rate'], seen['stdtol_min'] = pd.read_csv(path), rate, stdtol_min
        seen['correct_raw'] = correct_raw
        return data

    monkeypatch.setattr(prepare_accelerometry, 'preprocess', preprocess)

    assert nhanes.prepare_participant(archive, output_root, compress=compress) is eligible

    pd.testing.assert_frame_equal(seen['csv'], COMBINED)
    assert seen['rate'] == 80
    assert seen['stdtol_min'] == nhanes.RECALIBRATION_STDTOL_MIN  # the second calibration without flat windows
    assert seen['correct_raw'] is nhanes.hold_idle_sleep_readings  # firmware 1.5.0: idle sleep readings are replaced
    # The archive, not the deleted temporary CSV, is recorded as the source.
    source = {'path': str(archive.resolve()), 'size_bytes': archive.stat().st_size}
    assert json.loads((output / 'info.json').read_text()) == {
        **data.info, 'firmware': '1.5.0', 'cycle': cycle, 'source': source, 'Filename': source['path']
    }
    days = ({'day_1.b2nd'} if compress else {'day_1.npy', 'wear_1.npy'}) if eligible else set()
    assert {path.name for path in output.iterdir()} == days | {'info.json', 'wear_duration.csv'}
    assert [path.name for path in output_root.iterdir()] == [output.name]  # the temporary CSV is gone
    assert archive.read_bytes() == downloaded  # the download is left in place


@pytest.mark.parametrize(('firmware', 'as_recorded', 'replaced'), [
    ('2x2x0', False, True),  # the last version that stores one new reading per second of idle sleep
    ('2x3x0', False, False),  # holds the value without interruption: nothing to replace
    ('2x2x0', True, False),
    ('2x3x0', True, False),
])
def test_idle_sleep_readings_are_replaced_for_firmware_before_2_3_0_unless_as_recorded(
    tmp_path, monkeypatch, firmware, as_recorded, replaced
):
    archive = write_archive(tmp_path / f'{EID}.tar.bz2', (firmware,) * len(HOURS))
    preprocess = Mock(return_value=preprocessed(True))
    monkeypatch.setattr(prepare_accelerometry, 'preprocess', preprocess)

    assert nhanes.prepare_participant(archive, tmp_path / 'processed', as_recorded=as_recorded)

    correct_raw = preprocess.call_args.args[3]
    assert correct_raw is (nhanes.hold_idle_sleep_readings if replaced else None)


def test_single_readings_between_stretches_of_one_held_value_are_replaced():
    held, other = [0.1, 0.2, 0.3], [0.4, 0.5, 0.6]
    stretch = [held] * nhanes.MIN_HELD_SAMPLES
    moving = [[0.01 * i, 0.5, 0.5] for i in range(10)]
    rows = (moving + stretch + [[0.11, 0.2, 0.3]] + stretch + [[0.1, 0.2, 0.31]] + stretch  # two new readings
            + moving + [other] * nhanes.MIN_HELD_SAMPLES + [[0.9, 0.9, 0.9]] + stretch  # between different values
            + [held] * (nhanes.MIN_HELD_SAMPLES - 1) + [[0.7, 0.7, 0.7]] + moving)  # after a stretch that is too short
    times = pd.date_range('2000-01-03 23:59:59', periods=len(rows), freq='12500us')
    source = pd.DataFrame(rows, columns=['x', 'y', 'z'], index=times)
    recorded = source.copy()
    first, second = 10 + nhanes.MIN_HELD_SAMPLES, 11 + 2 * nhanes.MIN_HELD_SAMPLES

    info = nhanes.hold_idle_sleep_readings(source)

    changed = np.flatnonzero((source.to_numpy() != recorded.to_numpy()).any(axis=1))
    assert changed.tolist() == [first, second]
    assert (source.iloc[[first, second]].to_numpy() == held).all()
    unchanged = np.ones(len(source), bool)
    unchanged[[first, second]] = False
    pd.testing.assert_frame_equal(source[unchanged], recorded[unchanged])
    counts = info['idle_sleep_cleaning']
    assert counts['fresh_samples_replaced'] == 2
    assert counts['single_samples_between_stretches_of_different_value'] == 1
    assert counts['samples'] == len(rows)
    assert sum(counts['idle_samples_by_date'].values()) == counts['idle_samples']
    assert list(counts['idle_samples_by_date']) == ['2000-01-03', '2000-01-04']


def test_recording_without_held_stretches_is_left_as_it_is():
    times = pd.date_range('2000-01-03', periods=200, freq='12500us')
    source = pd.DataFrame({'x': np.arange(200) / 1000, 'y': 0.5, 'z': 0.5}, index=times)
    recorded = source.copy()

    info = nhanes.hold_idle_sleep_readings(source)

    pd.testing.assert_frame_equal(source, recorded)
    assert info['idle_sleep_cleaning']['fresh_samples_replaced'] == 0
    assert info['idle_sleep_cleaning']['fresh_sample_minus_held_value_median_mg'] is None


def test_output_name_overrides_the_seqn(tmp_path, monkeypatch):
    archive = write_archive(tmp_path / f'{EID}.tar.bz2')
    monkeypatch.setattr(prepare_accelerometry, 'preprocess', Mock(return_value=preprocessed(True)))

    assert nhanes.prepare_participant(archive, tmp_path / 'processed', output_name='p01')

    info = json.loads((tmp_path / 'processed' / 'p01' / 'info.json').read_text())
    assert info['cycle'] == '2011-2012'  # still from the archive's SEQN name


@pytest.mark.parametrize('filename', ['info.json', 'day_1.npy', 'wear_1.npy', 'wear_duration.csv', 'note.txt'])
def test_nonempty_output_fails_before_reading_the_archive(tmp_path, monkeypatch, filename):
    archive, output_root = tmp_path / f'{EID}.tar.bz2', tmp_path / 'processed'  # no archive: the folder comes first
    output = output_root / str(EID)
    output.mkdir(parents=True)
    (output / filename).write_text('existing result')
    preprocess = Mock()
    monkeypatch.setattr(prepare_accelerometry, 'preprocess', preprocess)

    for run in (lambda: nhanes.prepare_participant(archive, output_root),
                lambda: nhanes.main(['--file', str(archive), '--output', str(output_root)])):
        with pytest.raises(FileExistsError, match='is not empty'):
            run()

    assert (output / filename).read_text() == 'existing result'
    preprocess.assert_not_called()


@pytest.mark.parametrize(('firmware', 'found'), [
    (('1x5x0', '2x3x0', '1x5x0'), r"\['1.5.0', '2.3.0'\]"),  # mixed versions
    ((), r'\[\]'),  # no hourly acceleration files
])
def test_archive_without_one_firmware_version_is_rejected(tmp_path, firmware, found):
    archive = write_archive(tmp_path / f'{EID}.tar.bz2', firmware)

    with pytest.raises(ValueError, match=f'one firmware version, found {found}'):
        nhanes.prepare_participant(archive, tmp_path / 'processed')

    assert list((tmp_path / 'processed').iterdir()) == []  # no temporary folder left


def test_archive_not_stored_in_time_order_is_rejected(tmp_path):
    archive = write_archive(tmp_path / f'{EID}.tar.bz2', hours=sorted(HOURS, reverse=True))

    with pytest.raises(ValueError, match='not stored in time order'):
        nhanes.prepare_participant(archive, tmp_path / 'processed')

    assert list((tmp_path / 'processed').iterdir()) == []  # no temporary folder left


def test_missing_broken_or_misnamed_archive_is_raised_without_leftovers(tmp_path):
    output_root = tmp_path / 'processed'
    with pytest.raises(FileNotFoundError):
        nhanes.prepare_participant(tmp_path / f'{EID}.tar.bz2', output_root)

    (tmp_path / f'{EID}.tar.bz2').write_bytes(b'not a bzip2 archive')
    with pytest.raises(OSError, match='Invalid data stream'):  # bz2.open, which also catches truncated archives
        nhanes.prepare_participant(tmp_path / f'{EID}.tar.bz2', output_root)

    with pytest.raises(ValueError, match='expected a CDC .tar.bz2 archive'):
        nhanes.prepare_participant(tmp_path / f'{EID}.csv.gz', output_root)

    assert list(output_root.iterdir()) == []


def test_parser_error_is_raised_and_temporary_csv_removed(tmp_path, monkeypatch):
    archive = write_archive(tmp_path / f'{EID}.tar.bz2')
    monkeypatch.setattr(prepare_accelerometry, 'preprocess', Mock(side_effect=ValueError('invalid recording')))

    with pytest.raises(ValueError, match='invalid recording'):
        nhanes.prepare_participant(archive, tmp_path / 'processed')

    assert list((tmp_path / 'processed').iterdir()) == []


@pytest.mark.parametrize(('eligible', 'exit_code'), [(True, 0), (False, 3)])
def test_cli_file_exit_codes_follow_prepare_accelerometry(tmp_path, monkeypatch, eligible, exit_code):
    run = Mock(return_value=eligible)
    monkeypatch.setattr(nhanes, 'prepare_participant', run)

    argv = ['--file', str(tmp_path / 'a.tar.bz2'), '-o', str(tmp_path / 'o'), '--output-name', 'p', '--compress']
    assert nhanes.main(argv) == exit_code
    run.assert_called_once_with(tmp_path / 'a.tar.bz2', tmp_path / 'o', output_name='p', compress=True,
                                as_recorded=False)


def test_cli_as_recorded_keeps_the_idle_sleep_readings(tmp_path, monkeypatch):
    run = Mock(return_value=True)
    monkeypatch.setattr(nhanes, 'prepare_participant', run)

    assert nhanes.main(['--file', str(tmp_path / 'a.tar.bz2'), '-o', str(tmp_path / 'o'), '--as-recorded']) == 0
    run.assert_called_once_with(tmp_path / 'a.tar.bz2', tmp_path / 'o', output_name=None, compress=False,
                                as_recorded=True)


def test_cli_download(tmp_path, monkeypatch):
    download = Mock(return_value=[])
    monkeypatch.setattr(nhanes, 'download_archives', download)

    assert nhanes.main(['--download', str(tmp_path), '--workers', '4']) == 0
    download.assert_called_once_with(tmp_path, workers=4)


@pytest.mark.parametrize('argv', [
    ['--file', 'a.tar.bz2'],  # no --output
    ['--file', 'a.tar.bz2', '--download', 'archives', '-o', 'o'],  # both tasks
    ['-o', 'o'],  # no task
])
def test_cli_rejects_incomplete_or_mixed_tasks(argv):
    with pytest.raises(SystemExit) as stop:
        nhanes.main(argv)
    assert stop.value.code == 2

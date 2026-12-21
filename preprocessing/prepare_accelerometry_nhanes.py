"""Download NHANES 80 Hz wrist accelerometry and turn it into model-ready daily NPY files.

Usage::

    # 1. Download every participant archive from the CDC (14,693 files, about 2.5 TB), --workers at once.
    #    Archives already downloaded are skipped, so rerun the same command to resume.
    python -m preprocessing.prepare_accelerometry_nhanes --download archives [--workers 16]

    # 2. Preprocess one archive into processed/62161/, as prepare_accelerometry.py does for one recording.
    python -m preprocessing.prepare_accelerometry_nhanes --file archives/62161.tar.bz2 -o processed

Each archive holds hourly ``GT3XPLUS-AccelerationCalibrated-*.sensor.csv`` files. ``--file``
concatenates them into the ``time,x,y,z`` CSV that ``prepare_accelerometry.py`` reads (a temporary
file) and runs the parser at 80 Hz, with the same outputs, ``--compress`` option and exit codes
(0 days written, 3 no day passed quality control, 1 error). ``info.json`` also records the
monitor's firmware version and, when the file is named by its SEQN, the NHANES cycle.
Firmware before 2.3.0 stores one new reading every second of idle sleep mode, later firmware none. These readings
are replaced by the held value before any other step, so that every recording has the format of the later firmware
(see hold_idle_sleep_readings); ``info.json`` then has ``idle_sleep_cleaning``. ``--as-recorded`` keeps them.
A recording that fails the gravity calibration is calibrated again without the flat windows of idle
sleep mode (see RECALIBRATION_STDTOL_MIN); ``info.json`` then has ``CalibStdtolMin``.
The archive itself is left in place.
"""

import argparse
import bz2
import gzip
import logging
import re
import shutil
import sys
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen, urlretrieve

import numpy as np
import pandas as pd

from preprocessing.prepare_accelerometry import parse_recording

CYCLE_FOLDERS = {'2011-2012': 'pax_g', '2013-2014': 'pax_h'}  # https://ftp.cdc.gov/pub/<folder>/<SEQN>.tar.bz2
CYCLE_SEQNS = {'2011-2012': range(62161, 71917), '2013-2014': range(73557, 83732)}  # each cycle's participant IDs
# NHANES records at 80 Hz. Its millisecond timestamps alternate 12 and 13 ms steps; the
# parser's mean-interval estimate recovers 80 Hz, but the documented rate is passed anyway.
NOMINAL_SAMPLE_RATE_HZ = 80
# In idle sleep mode the monitor stores one held value while it is still. Firmware 2.5.0 holds a value about 12 mg
# (SD per axis) from the signal before it, and these flat windows make one in five of its recordings fail the
# gravity calibration (error limit 10 mg). A recording that fails is therefore calibrated again without flat
# windows: 10 s windows in which an axis has an SD of at most 0.5 mg (a held value has SD 0).
RECALIBRATION_STDTOL_MIN = 0.0005  # g
# Firmware before this version also stores one new reading every second of idle sleep mode (a single 80 Hz sample
# between two stretches of the held value); from this version on the value is held without interruption.
IDLE_SLEEP_HELD_FROM_FIRMWARE = (2, 3, 0)
MIN_HELD_SAMPLES = 40  # a held stretch: at least 0.5 s of identical x, y and z (chance repeats last 2-4 samples)
# Hourly files are named <kind>-<firmware, e.g. 1x5x0>.<serial>.<start time>-P0000.sensor.csv.
HOURLY_FILE = re.compile(r'GT3XPLUS-AccelerationCalibrated-(\d+)x(\d+)x(\d+)\.[^/]*\.csv$')


def participants():
    """Every (SEQN, cycle) pair with an archive on the CDC server, read from its folder listings."""
    pairs = []
    for cycle, folder in CYCLE_FOLDERS.items():
        url = f'https://ftp.cdc.gov/pub/{folder}/'
        with urlopen(url) as listing:
            eids = re.findall(rf'href="/pub/{folder}/(\d+)\.tar\.bz2"', listing.read().decode(), flags=re.IGNORECASE)
        if not eids:
            raise RuntimeError(f'no participant archives found in {url}')
        pairs += [(int(eid), cycle) for eid in eids]
    return pairs


def download_archives(archive_dir, pairs=None, workers=16):
    """Download the archives of (SEQN, cycle) pairs (default: everyone) into archive_dir; return their paths.

    Archives already there are skipped, and `workers` are downloaded at once. Each is written under a temporary
    name and renamed when complete, so an interrupted download is restarted, never reused.
    """
    archive_dir = Path(archive_dir).expanduser()
    archive_dir.mkdir(parents=True, exist_ok=True)
    pairs = participants() if pairs is None else pairs
    paths = [archive_dir / f'{eid}.tar.bz2' for eid, _ in pairs]
    missing = [(path, cycle) for path, (_, cycle) in zip(paths, pairs) if not path.is_file()]

    def download(job):
        path, cycle = job
        partial = path.with_name(f'.{path.name}.part')
        try:
            urlretrieve(f'https://ftp.cdc.gov/pub/{CYCLE_FOLDERS[cycle]}/{path.name}', partial)
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
        return path

    with ThreadPoolExecutor(workers) as pool:
        for number, path in enumerate(pool.map(download, missing), 1):
            print(f'{number}/{len(missing)} downloaded {path.name}')
    return paths


def hold_idle_sleep_readings(source):
    """Replace, in place, every single sample between two stretches of the same held value by that value.

    A stretch is at least MIN_HELD_SAMPLES consecutive samples with identical x, y and z. Returns the info.json
    entry, as correct_raw of prepare_accelerometry.preprocess, which then processes this signal.
    """
    axes = ['x', 'y', 'z']
    values = source[axes].to_numpy()
    same = np.zeros(len(values), bool)  # same as the previous sample on all three axes
    same[1:] = (values[1:] == values[:-1]).all(axis=1)
    edges = np.diff(np.concatenate([[0], same.view(np.int8), [0]]))
    first, last = np.flatnonzero(edges == 1) - 1, np.flatnonzero(edges == -1) - 1  # each stretch: samples first..last
    length = last - first + 1
    keep = length >= MIN_HELD_SAMPLES
    first, last, length = first[keep], last[keep], length[keep]
    one_between = first[1:] - last[:-1] == 2  # exactly one sample between two stretches
    same_value = (values[last[:-1]] == values[first[1:]]).all(axis=1)  # ... which hold the same value
    fresh = last[:-1][one_between & same_value] + 1

    idle = np.zeros(len(values), bool)  # idle sleep: the held stretches and the single samples between them
    for start, stop in zip(first, last):
        idle[start:stop + 1] = True
    idle[fresh] = True
    by_date = pd.Series(idle, index=source.index).groupby(source.index.normalize()).sum()
    difference = np.abs(values[fresh] - values[fresh - 1]).max(axis=1) if len(fresh) else np.zeros(0)
    counts = {
        'min_run_samples': MIN_HELD_SAMPLES,
        'samples': len(values),
        'held_stretches': len(length),
        'held_stretches_of_79_or_80_samples': int(np.isin(length, (79, 80)).sum()),
        'fresh_samples_replaced': len(fresh),
        'single_samples_between_stretches_of_different_value': int((one_between & ~same_value).sum()),
        'fresh_sample_minus_held_value_median_mg': float(np.median(difference) * 1000) if len(fresh) else None,
        'idle_samples': int(idle.sum()),
        'idle_samples_by_date': {str(date.date()): int(count) for date, count in by_date.items()},
    }
    source.iloc[fresh, [source.columns.get_loc(axis) for axis in axes]] = values[fresh - 1]
    return {'idle_sleep_cleaning': counts}


def prepare_participant(archive_path, output_root, *, output_name=None, compress=False, as_recorded=False):
    """Preprocess one ``<SEQN>.tar.bz2`` archive into ``<output_root>/<output_name>/``; return whether it was eligible.

    As prepare_accelerometry.parse_recording, which writes the output: output_name defaults to the file name without its
    extension (the SEQN), the output folder must be new or empty, errors are raised, and with compress days are
    written as .b2nd files holding their wear masks. The once-per-second idle sleep readings of firmware before
    2.3.0 are replaced by the held value (hold_idle_sleep_readings) unless as_recorded.
    """
    archive_path = Path(archive_path).expanduser()
    if not archive_path.name.endswith('.tar.bz2'):
        raise ValueError(f'expected a CDC .tar.bz2 archive, got {archive_path.name!r}')
    seqn = archive_path.name[: -len('.tar.bz2')]
    output_root = Path(output_root).expanduser()
    recording_dir = output_root / (output_name or seqn)
    # parse_recording checks this too, but only after the slow concatenation below
    if recording_dir.exists() and any(recording_dir.iterdir()):
        raise FileExistsError(f'{recording_dir} is not empty; use another folder or delete it')

    output_root.mkdir(parents=True, exist_ok=True)
    # A tar archive has no index and a bzip2 stream cannot seek back, so the archive is read once, as a stream, and
    # each hourly file is written as it is reached. The CDC stores them in time order, which is checked.
    with (
        bz2.open(archive_path) as decompressed,  # unlike mode 'r|bz2', raises EOFError if the archive is truncated
        tarfile.open(fileobj=decompressed, mode='r|') as archive,
        tempfile.TemporaryDirectory(prefix=f'.{recording_dir.name}-', dir=output_root) as temporary,
    ):
        csv_path = Path(temporary) / 'recording.csv.gz'
        names, firmware = [], set()
        with gzip.open(csv_path, 'wb', compresslevel=1) as output:
            output.write(b'time,x,y,z\n')
            for member in archive:
                match = HOURLY_FILE.search(member.name)
                if not match:
                    continue  # e.g. <SEQN>_Logs.csv
                firmware.add('.'.join(match.groups()))
                if len(firmware) > 1:
                    break  # reported below
                # The names differ only in their start hour, so in time order they increase.
                if names and member.name <= names[-1]:
                    raise ValueError(f'{archive_path}: hourly files are not stored in time order')
                names.append(member.name)
                with archive.extractfile(member) as source:
                    source.readline()  # drop the per-file header
                    shutil.copyfileobj(source, output)
                output.write(b'\n')  # in case an hourly file has no trailing newline
        if len(firmware) != 1:
            raise ValueError(f'{archive_path}: expected hourly files of one firmware version, found {sorted(firmware)}')
        # The SEQN is only in the file name, so a renamed archive gets no cycle.
        cycle = next((c for c, seqns in CYCLE_SEQNS.items() if seqn.isdigit() and int(seqn) in seqns), None)
        # The parser read the temporary CSV, which is deleted; record the archive as the source instead.
        source = {'path': str(archive_path.resolve()), 'size_bytes': archive_path.stat().st_size}
        firmware = firmware.pop()
        hold = not as_recorded and tuple(int(part) for part in firmware.split('.')) < IDLE_SLEEP_HELD_FROM_FIRMWARE
        return parse_recording(
            csv_path,
            output_root,
            output_name=recording_dir.name,
            input_sample_rate_hz=NOMINAL_SAMPLE_RATE_HZ,
            compress=compress,
            extra_info={'firmware': firmware, 'cycle': cycle, 'source': source, 'Filename': source['path']},
            recalibration_stdtol_min=RECALIBRATION_STDTOL_MIN,
            correct_raw=hold_idle_sleep_readings if hold else None,
        )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Download NHANES 80 Hz accelerometry archives, or preprocess one into daily NPY files.',
        epilog='download all (rerun to resume):  --download archives [--workers 16]\n'
               'preprocess one archive:          --file archives/62161.tar.bz2 --output processed\n'
               'Exit 3: no day passed quality control.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument('--download', type=Path, metavar='FOLDER', help='download every participant archive to FOLDER')
    parser.add_argument('--workers', type=int, default=16, help='downloads at once (with --download; default: 16)')
    task.add_argument('-f', '--file', type=Path, help='one downloaded <SEQN>.tar.bz2 archive to preprocess')
    parser.add_argument('-o', '--output', type=Path, help='root output directory (with --file)')
    parser.add_argument('--output-name', help='output subfolder (default: the SEQN from the file name)')
    parser.add_argument('--compress', action='store_true', help='write each day with its wear mask as one .b2nd file')
    parser.add_argument('--as-recorded', action='store_true',
                        help='keep the once-per-second idle sleep readings of firmware before 2.3.0')
    args = parser.parse_args(argv)
    if args.file and args.output is None:
        parser.error('--file needs --output')
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    if args.download:
        download_archives(args.download, workers=args.workers)
        return 0
    # Exit status: 0 days written, 3 failed quality control (no days written), 1 error (traceback printed).
    eligible = prepare_participant(
        args.file, args.output, output_name=args.output_name, compress=args.compress, as_recorded=args.as_recorded
    )
    return 0 if eligible else 3


if __name__ == '__main__':
    sys.exit(main())

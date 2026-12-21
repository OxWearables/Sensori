#!/usr/bin/env python3
"""Convert one wearable recording into model-ready daily NumPy arrays.

Input: an ActiPy-readable .cwa, .gt3x or .bin file (optionally .gz) or a
time,x,y,z CSV. Example::

    python prepare_accelerometry.py --file participant.cwa.gz --output processed

The recording is low-pass filtered at 5 Hz, gravity-calibrated, checked for non-wear and
resampled to 10 Hz. It is eligible if ActiPy's read, calibration and filter checks pass,
mean ENMO is at most 200 mg, it has fewer than 10 interrupts and at least one complete day.
For an eligible recording, every complete calendar day is written as ``day_<i>.npy``
(float32 XYZ in g, shape (1440, 600, 3)) with ``wear_<i>.npy`` (worn samples per minute,
uint16, shape (1440,); the released model was trained on days worn at least 22 hours). ``i`` counts
calendar days from the first recorded date, so skipped days leave gaps. ``wear_duration.csv``
lists every date and ``info.json`` the quality-control results. With ``--compress``, each day is one
``day_<i>.b2nd`` file instead: the same array, losslessly compressed with Blosc2 (about 72% of the size), with
its wear mask stored in the file's metadata (``vlmeta['wear']``), so there are no ``wear_<i>.npy`` files. To get
the same four outputs in memory (e.g. to embed them directly), call ``preprocess()`` instead. Changing the
constants below makes the arrays incompatible with the released model.
"""

import argparse
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import actipy
import blosc2
import numpy as np
import pandas as pd

LOGGER = logging.getLogger('prepare_accelerometry')

# 2.1.0: optional second calibration without flat windows (recalibration_stdtol_min)
# 2.2.0: optional correction of the raw signal (correct_raw)
SCRIPT_VERSION = '2.2.0'

SECONDS_PER_DAY = 24 * 60 * 60
TARGET_SAMPLE_RATE_HZ = 10
LOWPASS_HZ = 5.0
WINDOW_SECONDS = 60  # one window per minute, the model's input unit
MAX_MEAN_ACCELERATION_MG = 200.0
MAX_INTERRUPTS_EXCLUSIVE = 10
SAMPLES_PER_DAY = TARGET_SAMPLE_RATE_HZ * SECONDS_PER_DAY
SAMPLES_PER_WINDOW = TARGET_SAMPLE_RATE_HZ * WINDOW_SECONDS

SUFFIXES = ('.cwa', '.cwa.gz', '.gt3x', '.gt3x.gz', '.bin', '.bin.gz', '.csv', '.csv.gz')
CSV_SUFFIXES = ('.csv', '.csv.gz')
COMPRESSED_DAY_SUFFIX = '.b2nd'  # --compress: Blosc2 NDArray days, each holding its wear mask


def _atomic_write(
    path: Path, content: np.ndarray | pd.DataFrame | dict[str, Any], wear: np.ndarray | None = None
) -> None:
    """Write an array (.npy/.b2nd), table (.csv) or dict (.json) via a temporary file (no partial file on a crash).

    A .b2nd day also stores ``wear`` (its wear mask), compressed, in the file's metadata.
    """
    temporary = path.with_name(f'.{path.name}.tmp')
    try:
        if isinstance(content, np.ndarray) and path.suffix == COMPRESSED_DAY_SUFFIX:
            # Lossless, one chunk per day; LZ4HC with bit shuffling is the fastest Blosc2 codec to decode.
            cparams = blosc2.CParams(
                codec=blosc2.Codec.LZ4HC,
                clevel=5,
                typesize=content.itemsize,
                filters=[blosc2.Filter.BITSHUFFLE],
                filters_meta=[0],
            )
            day = blosc2.asarray(content, urlpath=str(temporary), mode='w', chunks=content.shape, cparams=cparams)
            if wear is not None:
                day.vlmeta['wear'] = wear
            del day  # close the file before it is renamed
        elif isinstance(content, np.ndarray):
            with temporary.open('wb') as handle:  # a handle, because np.save appends .npy to other names
                np.save(handle, content, allow_pickle=False)
        elif isinstance(content, pd.DataFrame):
            content.to_csv(temporary, index=False)
        else:
            # default= turns NumPy values (e.g. ActiPy's np.int64 counts) into Python ones, anything else into text.
            # NaN/Infinity (e.g. calibration errors of a failed calibration) are not valid JSON: reading the text
            # back with parse_constant turns them into null, and allow_nan=False makes sure none remain.
            to_python = lambda o: o.tolist() if isinstance(o, (np.generic, np.ndarray)) else str(o)  # noqa: E731
            content = json.loads(json.dumps(content, default=to_python), parse_constant=lambda _: None)
            text = json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False)
            temporary.write_text(text + '\n', encoding='utf-8')
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_recording(
    path: Path,
    input_sample_rate_hz: float | None,
    recalibration_stdtol_min: float | None = None,
    correct_raw: Callable[[pd.DataFrame], dict] | None = None,
) -> tuple[pd.DataFrame, dict, dict, float | None]:
    """Read and process the recording once; return the 10 Hz signal with a per-sample wear flag.

    Returns (data with columns time, x, y, z, is_wear; ActiPy metadata; non-wear metadata; CSV rate inferred from
    the timestamps, or None for device files). With correct_raw (see preprocess), the raw signal is corrected first
    and everything after, from the filter to the non-wear detection, uses the corrected signal.
    """
    options = {'lowpass_hz': LOWPASS_HZ, 'calibrate_gravity': True, 'detect_nonwear': False, 'resample_hz': None}
    inferred_rate = None
    if path.name.lower().endswith(CSV_SUFFIXES):
        source = pd.read_csv(path, usecols=['time', 'x', 'y', 'z'])
        source = source.set_index(pd.to_datetime(source.pop('time')))[['x', 'y', 'z']].astype(float)
        if not np.isfinite(source.to_numpy()).all():
            raise ValueError('CSV acceleration values must all be present and finite')
        if not (source.index.is_monotonic_increasing and source.index.is_unique):
            raise ValueError('CSV timestamps must be strictly increasing')
        steps = (source.index[1:] - source.index[:-1]).total_seconds().to_numpy()  # seconds between samples
        # Mean of the intervals near the typical (median) one, so gaps and dropped samples are left out. The mean,
        # not the median itself: millisecond timestamps make an 80 Hz recording alternate 12 and 13 ms steps.
        inferred_rate = 1.0 / float(steps[steps <= 1.5 * np.median(steps)].mean())
        rate = input_sample_rate_hz or inferred_rate
        if not rate > 2 * LOWPASS_HZ:  # also rejects NaN, when there are no usable intervals
            raise ValueError(f'CSV sample rate must exceed {2 * LOWPASS_HZ:g} Hz for the low-pass filter; got {rate:g}')
        if input_sample_rate_hz is None:
            LOGGER.info('Inferred CSV input sample rate: %.6g Hz', rate)
        elif not np.isclose(rate, inferred_rate, rtol=0.01):
            LOGGER.warning('Given CSV rate %.6g Hz differs from the timestamp-derived %.6g Hz', rate, inferred_rate)
        correction_info = {} if correct_raw is None else correct_raw(source)  # in place, before the filter
        data, info = actipy.process(source, rate, **options)
        info = {**info, **correction_info}
        # actipy.process does not report these for CSV input. Interrupts are gaps longer than 1 s, as actipy
        # counts them for device files.
        info = {**info, 'Filename': str(path), 'SampleRate': rate, 'ReadOK': 1, 'NumInterrupts': int((steps > 1).sum())}
        del source
    else:
        data, info = actipy.read_device(str(path), **options)
    if len(data) == 0:
        raise ValueError(f'ActiPy returned no samples for {path}')
    if recalibration_stdtol_min is not None and not info['CalibOK']:
        # ActiPy returns a recording that failed calibration as it was (filtered, not calibrated), so the calibration
        # is repeated on it without flat windows: those in which an axis has an SD of at most this minimum.
        data, recalibration = actipy.processing.calibrate_gravity(data, stdtol_min=recalibration_stdtol_min)
        info = {**info, **recalibration, 'CalibStdtolMin': recalibration_stdtol_min}

    # flag_nonwear overwrites non-wear samples with NaN, so the wear flag and the signal come from separate frames,
    # in ActiPy's own flag-then-resample order, instead of reading and calibrating the recording twice.
    wear, wear_info = actipy.processing.flag_nonwear(data)
    signal, resample_info = actipy.processing.resample(data, TARGET_SAMPLE_RATE_HZ)
    wear, _ = actipy.processing.resample(wear, TARGET_SAMPLE_RATE_HZ)  # same timestamps as signal
    del data

    signal = signal[['x', 'y', 'z']].astype('float32')
    signal['is_wear'] = wear[['x', 'y', 'z']].notna().all(axis=1).to_numpy()
    signal.index.name = 'time'
    return signal.reset_index(), {**info, **resample_info}, dict(wear_info), inferred_rate


def _daily_summary(data: pd.DataFrame) -> pd.DataFrame:
    """One row per calendar day: sample count, wear time, and whether the day is complete (24 h of finite samples)."""
    days = data.assign(
        date=data['time'].dt.normalize(),
        finite=np.isfinite(data[['x', 'y', 'z']].to_numpy()).all(axis=1),
    ).groupby('date', sort=True)
    summary = days.agg(sample_count=('is_wear', 'size'), wear_samples=('is_wear', 'sum'), finite=('finite', 'all'))
    summary['wear_seconds'] = summary['wear_samples'] / TARGET_SAMPLE_RATE_HZ
    summary['complete_day'] = (summary['sample_count'] == SAMPLES_PER_DAY) & summary.pop('finite')
    summary['output_file'] = ''
    summary['wear_file'] = ''
    return summary.reset_index().rename(columns={'date': 'time'})


@dataclass(frozen=True)
class Preprocessed:
    """Model-ready output of one recording; parse_recording() writes each field to its file(s)."""

    days: np.ndarray  # (n, 1440, 600, 3) float32 in g -> day_<i>.npy; empty if the recording failed quality control
    wear: np.ndarray  # (n, 1440) uint16, worn samples per minute -> wear_<i>.npy
    summary: pd.DataFrame  # one row per calendar day, with each output day's file names -> wear_duration.csv
    info: dict[str, Any]  # recording metadata and quality control -> info.json


def preprocess(
    input_path: Path,
    input_sample_rate_hz: float | None = None,
    recalibration_stdtol_min: float | None = None,
    correct_raw: Callable[[pd.DataFrame], dict] | None = None,
) -> Preprocessed:
    """Raw recording -> model-ready days in memory; nothing is written.

    With recalibration_stdtol_min (in g), a recording whose gravity calibration fails is calibrated again without
    flat windows (ActiPy's stdtol_min); its info then has CalibStdtolMin and the results of the second calibration.
    correct_raw (CSV input only) removes a known artefact from the raw signal before anything else: it changes x, y
    and z of the frame it is given in place and returns a dict that is added to info. The filter, the gravity
    calibration, the non-wear detection and the days then all use the corrected signal.
    """
    input_path = Path(input_path).expanduser()
    is_csv = input_path.name.lower().endswith(CSV_SUFFIXES)
    if input_sample_rate_hz is not None and not (is_csv and input_sample_rate_hz > 0):
        raise ValueError('--input-sample-rate must be a positive number and applies only to CSV input')
    if correct_raw is not None and not is_csv:
        raise ValueError('correct_raw applies only to CSV input')

    LOGGER.info('Processing %s', input_path)
    data, info, wear_info, inferred_rate = _read_recording(
        input_path, input_sample_rate_hz, recalibration_stdtol_min, correct_raw
    )
    summary = _daily_summary(data)

    xyz = data[['x', 'y', 'z']].astype('float64')
    enmo = (np.sqrt(xyz['x'] ** 2 + xyz['y'] ** 2 + xyz['z'] ** 2) - 1.0).clip(lower=0) * 1000
    mean_acceleration_mg = float(enmo.mean())  # pandas skips samples with NaN
    criteria = {
        'read_ok': bool(info['ReadOK']),
        'calibration_ok': bool(info['CalibOK']),
        'lowpass_ok': bool(info['LowpassOK']),
        'interrupts_ok': int(info['NumInterrupts']) < MAX_INTERRUPTS_EXCLUSIVE,
        'mean_acceleration_ok': mean_acceleration_mg <= MAX_MEAN_ACCELERATION_MG,  # False when NaN
        'complete_day_available': bool(summary['complete_day'].any()),
    }
    eligible = all(criteria.values())

    days, wear = [], []
    if eligible:
        dates = data['time'].dt.normalize()
        first_date = summary['time'].iloc[0]
        for row in summary.index[summary['complete_day']]:
            day = summary.loc[row, 'time']
            day_data = data[dates == day]
            index = (day - first_date).days  # calendar-day number, so skipped days leave gaps
            # complete_day guarantees SAMPLES_PER_DAY finite samples, so both reshapes are exact
            days.append(day_data[['x', 'y', 'z']].to_numpy(np.float32).reshape(-1, SAMPLES_PER_WINDOW, 3))
            wear.append(day_data['is_wear'].to_numpy().reshape(-1, SAMPLES_PER_WINDOW).sum(axis=1).astype(np.uint16))
            summary.loc[row, ['output_file', 'wear_file']] = [f'day_{index}.npy', f'wear_{index}.npy']
    else:
        LOGGER.warning('Failed quality control: %s', ', '.join(k for k, ok in criteria.items() if not ok))

    # Per-day details (wear time, completeness, file names) are in summary; the settings follow from script_version.
    info.update(
        {
            'script_version': SCRIPT_VERSION,
            'source': {'path': str(input_path.resolve()), 'size_bytes': input_path.stat().st_size},
            'input_sample_rate_hz': input_sample_rate_hz,
            'inferred_input_sample_rate_hz': inferred_rate,
            'mean_acceleration_mg': mean_acceleration_mg,
            'eligibility': criteria,
            'participant_eligibility': int(eligible),
            'days_written': len(days),
            'nonwear_detection': {
                key: wear_info[key] for key in ('WearTime(days)', 'NonwearTime(days)', 'NumNonwearEpisodes')
            },
        }
    )
    windows = SAMPLES_PER_DAY // SAMPLES_PER_WINDOW
    return Preprocessed(  # reshape(-1, ...) also gives the right shape, with 0 days, when there are none
        days=np.array(days, np.float32).reshape(-1, windows, SAMPLES_PER_WINDOW, 3),
        wear=np.array(wear, np.uint16).reshape(-1, windows),
        summary=summary,
        info=info,
    )


def parse_recording(
    input_path: Path,
    output_root: Path,
    *,
    output_name: str | None = None,
    input_sample_rate_hz: float | None = None,
    compress: bool = False,
    extra_info: dict[str, Any] | None = None,
    recalibration_stdtol_min: float | None = None,
    correct_raw: Callable[[pd.DataFrame], dict] | None = None,
) -> bool:
    """preprocess() one recording and write it to ``<output_root>/<output_name>/``; return whether it was eligible.

    The folder must be new or empty: to reprocess, use another folder or delete the old one. With compress, each
    day and its wear mask are written as one lossless Blosc2 ``day_<i>.b2nd`` file instead of ``day_<i>.npy`` and
    ``wear_<i>.npy``; wear_duration.csv then names that file in both output_file and wear_file. extra_info is added
    to info.json, e.g. device details that a CSV recording does not contain. recalibration_stdtol_min and
    correct_raw are passed to preprocess().
    """
    input_path = Path(input_path).expanduser()
    suffix = next((s for s in SUFFIXES if input_path.name.lower().endswith(s)), None)
    if suffix is None:
        raise ValueError(f'unsupported input {input_path.name!r}; expected one of {", ".join(SUFFIXES)}')
    # default folder name: the filename without its extension, e.g. p01.cwa.gz -> p01
    recording_dir = Path(output_root).expanduser() / (output_name or input_path.name[: -len(suffix)])
    if recording_dir.exists() and any(recording_dir.iterdir()):
        raise FileExistsError(f'{recording_dir} is not empty; use another folder or delete it')

    result = preprocess(input_path, input_sample_rate_hz, recalibration_stdtol_min, correct_raw)
    summary = result.summary
    if compress:  # one file per day, holding the wear mask too
        output_file = summary['output_file'].str.replace('.npy', COMPRESSED_DAY_SUFFIX)
        summary = summary.assign(output_file=output_file, wear_file=output_file)
    recording_dir.mkdir(parents=True, exist_ok=True)
    written = summary[summary['output_file'] != '']
    for day, wear, day_file, wear_file in zip(result.days, result.wear, written['output_file'], written['wear_file']):
        if compress:
            _atomic_write(recording_dir / day_file, day, wear)
        else:
            _atomic_write(recording_dir / day_file, day)
            _atomic_write(recording_dir / wear_file, wear)
    _atomic_write(recording_dir / 'wear_duration.csv', summary)
    # last, so its presence marks a finished run
    _atomic_write(recording_dir / 'info.json', {**result.info, **(extra_info or {})})
    LOGGER.info('Wrote %d day(s) to %s', len(result.days), recording_dir)
    return bool(result.info['participant_eligibility'])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description='Convert one wearable recording into model-ready daily NPY files.',
        epilog='Days are float32 XYZ in g, shape (1440, 600, 3). Exit 3: the recording failed quality control.',
    )
    parser.add_argument('-f', '--file', required=True, type=Path, help='.cwa/.gt3x/.bin(.gz) or time,x,y,z CSV')
    parser.add_argument('-o', '--output', required=True, type=Path, help='root output directory')
    parser.add_argument('--output-name', help='output subfolder (default: the filename without its extension)')
    parser.add_argument('--input-sample-rate', type=float, metavar='HZ', help='CSV rate (default: from timestamps)')
    parser.add_argument('--compress', action='store_true', help='write each day with its wear mask as one .b2nd file')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    # Exit status: 0 days written, 3 failed quality control (no days written), 1 error (traceback printed).
    eligible = parse_recording(
        args.file,
        args.output,
        output_name=args.output_name,
        input_sample_rate_hz=args.input_sample_rate,
        compress=args.compress,
    )
    return 0 if eligible else 3


if __name__ == '__main__':
    sys.exit(main())

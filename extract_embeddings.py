"""Preprocess a raw wrist accelerometer recording and embed its days with Sensori.

    python extract_embeddings.py -f recording.cwa -o output --checkpoint sensori_pretrained.pt

Download sensori_pretrained.pt (or sensori_finetuned.pt) from https://huggingface.co/light156/Sensori first. The
recording is first run through preprocessing/prepare_accelerometry.py, which writes <output>/<name>/ (day_<i>.npy,
wear_<i>.npy, wear_duration.csv, info.json). day_embeddings.csv is added there: one row per day worn at least
--min-wear-hours (default 22, as in the paper), with day_file, date, wear_hours and emb_000 ... emb_767.

Only the worn five-minute periods of a day are embedded: a period is worn when each of its five minutes has at least
90% of its samples worn, and the other periods are left out of the model's attention and of the average. Each day
embedding is scaled to unit length. The model runs on the CPU.

Exit codes: 0 days embedded, 3 none (failed quality control or no day worn long enough).
"""

import argparse
import logging
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from preprocessing import prepare_accelerometry
from preprocessing.prepare_accelerometry import SUFFIXES
from sensori.datasets import read_day, read_wear
from sensori.model import load_sensori

LOGGER = logging.getLogger('extract_embeddings')
MINUTES, SAMPLES_PER_MINUTE, MINUTES_PER_PERIOD = 1440, 600, 5
WORN_MINUTE_SAMPLES = math.ceil(0.9 * SAMPLES_PER_MINUTE)  # 540


def worn_periods(wear):
    """(days, 288) bool: five-minute periods whose five minutes all have at least 540 of 600 samples worn.

    wear is each day's worn samples per minute, (days, 1440) integers from 0 to 600 (wear_<i>.npy).
    """
    wear = np.asarray(wear)
    if wear.ndim != 2 or wear.shape[1] != MINUTES:
        raise ValueError(f'wear mask must be (days, {MINUTES}), got {wear.shape}')
    if not np.issubdtype(wear.dtype, np.integer):
        raise ValueError(f'wear mask must count worn samples (integers), got {wear.dtype}')
    if wear.size and (wear.min() < 0 or wear.max() > SAMPLES_PER_MINUTE):
        raise ValueError(f'wear mask values must be 0 to {SAMPLES_PER_MINUTE}, got {wear.min()} to {wear.max()}')
    worn_minutes = wear >= WORN_MINUTE_SAMPLES
    return worn_minutes.reshape(len(wear), MINUTES // MINUTES_PER_PERIOD, MINUTES_PER_PERIOD).all(axis=2)


def embed_days(model, days, wear):
    """(days, encoder_dim) float32 unit-length embeddings of (days, 1440, 600, 3) days from their worn periods.

    A fully worn day gets the model's own day embedding; on a partly worn day the periods that are not worn
    (worn_periods) are left out of attention and of the average. Each embedding is then scaled to unit length, as the
    paper's fine-tuned embeddings. Every day needs a worn period. Runs on the CPU in float32, one day at a time.
    """
    kept = worn_periods(wear)
    if len(kept) != len(days):
        raise ValueError(f'{len(days)} days but {len(kept)} wear masks')
    if not kept.any(axis=1).all():
        raise ValueError('a day has no worn five-minute period')
    outputs = [np.empty((0, model.cfg.encoder_dim), np.float32)]
    with torch.no_grad():
        for day, day_kept in zip(days, kept):
            tokens = model(torch.from_numpy(np.ascontiguousarray(day))[None], output='pre_token')
            if day_kept.all():
                embedding = model.encoder(tokens).mean(dim=1)  # the model's own day embedding (output='embedding')
            else:
                keep = torch.from_numpy(day_kept)
                h = tokens + model.encoder.positional_encoding[:tokens.size(1)].transpose(0, 1).to(tokens.dtype)
                for layer in model.encoder.layers:
                    h = layer(h, src_key_padding_mask=~keep[None])
                embedding = model.encoder.layer_norm(h)[:, keep].mean(dim=1)
            outputs.append(F.normalize(embedding, dim=1).numpy())
    return np.concatenate(outputs)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Preprocess one raw accelerometer recording and embed its days.')
    parser.add_argument('-f', '--file', required=True, type=Path, help=f'raw recording ({", ".join(SUFFIXES)})')
    parser.add_argument('-o', '--output', required=True, type=Path, help='root output directory')
    parser.add_argument('--checkpoint', required=True, type=Path,
                        help='sensori_pretrained.pt from https://huggingface.co/light156/Sensori')
    parser.add_argument('--min-wear-hours', type=float, default=22.0,
                        help='embed days worn at least this long (default: 22, as in the paper)')
    args = parser.parse_args(argv)
    if not 0 <= args.min_wear_hours <= 24:  # also refuses nan
        parser.error(f'--min-wear-hours must be 0 to 24, got {args.min_wear_hours}')
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

    model = load_sensori(args.checkpoint, 'cpu')  # first, so that a wrong path fails before preprocessing
    status = prepare_accelerometry.main(['-f', str(args.file), '-o', str(args.output)])
    if status != 0:  # 3: failed quality control
        return status
    suffix = next(s for s in SUFFIXES if args.file.name.lower().endswith(s))
    folder = args.output.expanduser() / args.file.name[: -len(suffix)]  # the folder prepare_accelerometry.py wrote

    summary = pd.read_csv(folder / 'wear_duration.csv', keep_default_na=False)
    summary = summary[(summary['output_file'] != '') & (summary['wear_seconds'] >= args.min_wear_hours * 3600)]
    if len(summary):  # with a small --min-wear-hours, a day may have no worn five-minute period
        wear = np.stack([read_wear(folder / name) for name in summary['wear_file']])
        has_worn = worn_periods(wear).any(axis=1)
        if not has_worn.all():
            LOGGER.warning('%d day(s) with no worn five-minute period skipped', (~has_worn).sum())
        summary, wear = summary[has_worn], wear[has_worn]
    if len(summary) == 0:
        LOGGER.warning('no complete day worn at least %g hours', args.min_wear_hours)
        return 3

    days = np.stack([read_day(folder / name) for name in summary['output_file']])
    embeddings = embed_days(model, days, wear)
    table = pd.DataFrame(embeddings, columns=[f'emb_{i:03d}' for i in range(embeddings.shape[1])])
    table.insert(0, 'day_file', summary['output_file'].to_numpy())
    table.insert(1, 'date', summary['time'].str[:10].to_numpy())
    table.insert(2, 'wear_hours', (summary['wear_seconds'] / 3600).round(2).to_numpy())
    table.to_csv(folder / 'day_embeddings.csv', index=False, float_format='%.9g')
    LOGGER.info('%d day(s) embedded to %s', len(table), folder / 'day_embeddings.csv')
    return 0


if __name__ == '__main__':
    sys.exit(main())

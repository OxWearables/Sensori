---
title: Extract Sensori embeddings from raw NHANES recordings
permalink: /tutorials/nhanes_extract_embeddings/
subtitle: Preprocesses the raw recordings of two NHANES participants, embeds their days and compares the embeddings with the released ones.
order: 1
source_notebook: tutorials/nhanes_extract_embeddings.ipynb
tutorial_previous:
  url: /tutorials/
  title: Browse all tutorials
tutorial_next:
  url: /tutorials/nhanes_pretraining/
  title: Pretrain Sensori on NHANES
steps:
  - id: preprocess-two-participants
    label: Preprocess
  - id: output-files
    label: Output files
  - id: calculate-day-level-embeddings
    label: Embed days
  - id: compare-with-the-released-embeddings
    label: Compare
  - id: the-full-cohort
    label: The full cohort
  - id: your-own-recordings
    label: Your own recordings
---

Install the project first with `pip install -e .` from the repository root.
Embedding uses a GPU when one is available.

## Preprocess two participants

The notebook downloads the raw 80 Hz recordings of two NHANES participants, one
from each survey cycle, and turns them into model-ready days:

```python
from pathlib import Path

from preprocessing.prepare_accelerometry_nhanes import download_archives, prepare_participant

ARCHIVE_DIR = Path("nhanes_archives")
OUTPUT_DIR = Path("nhanes_days")  # one folder per participant; each must be new or empty
PARTICIPANTS = [(62164, "2011-2012"), (73558, "2013-2014")]

archives = download_archives(ARCHIVE_DIR, PARTICIPANTS)  # about 170 MB per archive
for archive in archives:
    prepare_participant(archive, OUTPUT_DIR, compress=True)
```

Each recording goes through the fixed path of the released model:

```text
5 Hz low-pass filter → gravity calibration → non-wear detection
→ 10 Hz resampling → calendar-day segmentation → quality control
```

NHANES devices with firmware before 2.3.0 store one new reading every second of
idle sleep mode, later firmware none. These readings are replaced by the held
value first, so that every recording has the format of the later firmware.

## Output files

Each participant folder has the layout of the Zenodo archives:

- `day_<i>.b2nd`: one calendar day of acceleration, float32 in g, shape
  (1440, 600, 3) (minutes × samples at 10 Hz × axes), with the number of worn
  samples in each minute in its metadata.
- `wear_duration.csv`: one row per recorded date, with its wear time.
- `info.json`: quality control and preprocessing details.

```python
import blosc2

day_file = blosc2.open("nhanes_days/62164/day_1.b2nd", mode="r")
day = day_file[:]                # float32, shape (1440, 600, 3)
wear = day_file.vlmeta["wear"]   # uint16, shape (1440,)
```

## Calculate day-level embeddings

The inference entry point embeds every day worn for at least 22 hours with the
pretrained weights, downloaded automatically from Hugging Face:

```bash
python src/main.py mode=inference \
  '~test_data.datasets' "+test_data.datasets={nhanes: '/path/to/nhanes_days'}" \
  hydra.run.dir=nhanes_inference
```

`nhanes_inference/embeddings/nhanes_embs.npy` maps each participant to an array
of day embeddings (days × 768).

## Compare with the released embeddings

The released `nhanes_embs.npy` on
[Zenodo](https://doi.org/10.5281/zenodo.25455385) (253 MB) holds the
embeddings of every NHANES 2011–2014 participant with such a day:

```python
import numpy as np

ours = np.load("nhanes_inference/embeddings/nhanes_embs.npy", allow_pickle=True).item()
released = np.load("zenodo/nhanes_embs.npy", allow_pickle=True).item()
for seqn, days in ours.items():
    print(seqn, np.abs(days - released[seqn]).max())
```

For both participants, all seven days matched the released embeddings exactly.

## The full cohort

The CDC holds 14,693 participant archives, about 2.5 TB. Download them all
(rerun to resume), then preprocess each archive on its own, for example one per
job of a scheduler array:

```bash
python -m preprocessing.prepare_accelerometry_nhanes --download /path/to/archives
python -m preprocessing.prepare_accelerometry_nhanes \
  --file /path/to/archives/62164.tar.bz2 --output /path/to/nhanes --compress
```

The preprocessed participants aged 43–79 years are on
[Zenodo](https://doi.org/10.5281/zenodo.25455385).

## Your own recordings

For CWA, GT3X, BIN or `time,x,y,z` CSV recordings (optionally gzipped), use
`extract_embeddings.py`, or `python -m preprocessing.prepare_accelerometry`
followed by the inference command above, as described in the
[README](https://github.com/OxWearables/Sensori#usage).

---
title: NHANES evaluation
permalink: /tutorials/nhanes_evaluation/
subtitle: Evaluates day-level embeddings on public NHANES health and physical function outcomes.
order: 3
source_notebook: tutorials/nhanes_evaluation.ipynb
tutorial_previous:
  url: /tutorials/nhanes_pretraining/
  title: Pretrain Sensori on NHANES
tutorial_next:
  url: /tutorials/har_evaluation/
  title: Human activity recognition (HAR) evaluation
steps:
  - id: load-sensori-embeddings
    label: Load embeddings
  - id: prepare-the-nhanes-tabular-data
    label: Tabular data
  - id: build-participant-level-embeddings
    label: Participant embeddings
  - id: linear-probes
    label: Linear probes
  - id: results
    label: Results
---

## Load Sensori embeddings

The notebook downloads the released day embeddings of NHANES 2011–2014
(`nhanes_embs.npy`, 253 MB) from
[Zenodo](https://doi.org/10.5281/zenodo.25455385):

```python
import urllib.request
from pathlib import Path

EMBEDDING_PATH = Path("zenodo") / "nhanes_embs.npy"
if not EMBEDDING_PATH.exists():
    EMBEDDING_PATH.parent.mkdir(exist_ok=True)
    urllib.request.urlretrieve(
        "https://zenodo.org/records/25455385/files/nhanes_embs.npy?download=1", EMBEDDING_PATH
    )
```

To use your own, run inference on the
[full cohort]({{ '/tutorials/nhanes_extract_embeddings/' | relative_url }}#the-full-cohort)
and point `EMBEDDING_PATH` at the `nhanes_embs.npy` it writes. The two
participants of the first tutorial are too few for five-fold evaluation.

## Prepare the NHANES tabular data

```python
from pathlib import Path

from preprocessing.prepare_tabular_nhanes import prepare_tabular

TABULAR_DIR = Path("nhanes_tabular_files").resolve()
tabular = prepare_tabular(TABULAR_DIR, TABULAR_DIR / "nhanes_tabular.csv")
```

The source XPT tables are downloaded from the CDC and reused on later runs.
Only participants with public physical-activity-monitor data are kept.

## Build participant-level embeddings

Each valid day embedding is L2-normalized before a participant's days are
averaged, giving one 768-dimensional vector per participant:

```python
import numpy as np

day_embeddings = np.load(EMBEDDING_PATH, allow_pickle=True).item()
participant_embeddings = {}
for participant, days in day_embeddings.items():
    days = np.asarray(days, dtype=np.float32)
    norms = np.linalg.norm(days, axis=1)
    valid = np.isfinite(norms) & (norms > 0)
    if valid.any():
        participant_embeddings[str(participant)] = (days[valid] / norms[valid, None]).mean(axis=0)
```

The notebook then inner-joins these with the tabular data, so the analysis
cohort is the participants with both tabular data and at least one valid day
embedding.

## Linear probes

The targets are three harmonized traits (smoking status, alcohol drinking
status and self-rated health) and 19 physical function items, for participants
aged 43–79 years, the age span of the UK Biobank accelerometry cohort.

Two feature sets are compared with logistic regression in five folds: age, sex and BMI; and the Sensori embedding. Imputation and
standardization are fitted inside each training fold. To save time, the
regularization is fixed (`C=1` for age, sex and BMI, `C=0.001` for the
embedding) rather than selected by inner cross-validation as in the paper;
sweeping it gives very similar results.

## Results

<figure class="tutorial-figure tutorial-figure-wide">
  <img src="{{ '/assets/images/tutorials/nhanes-linear-probe-auroc.png' | relative_url }}" width="810" height="987" loading="lazy" alt="AUROC of age, sex and BMI and of the Sensori embedding for three harmonized traits and 19 physical function items in NHANES; the Sensori embedding is higher for every outcome.">
  <figcaption>Mean AUROC ± s.d. across five folds. The bars show fold-to-fold variation.</figcaption>
</figure>

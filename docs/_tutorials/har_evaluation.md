---
title: Human activity recognition (HAR) evaluation
permalink: /tutorials/har_evaluation/
subtitle: Evaluates minute-level embeddings on public HAR datasets.
order: 4
source_notebook: tutorials/har_evaluation.ipynb
tutorial_previous:
  url: /tutorials/nhanes_evaluation/
  title: NHANES evaluation
tutorial_next:
  url: /tutorials/
  title: Browse all tutorials
steps:
  - id: prepare-public-datasets
    label: Prepare HAR data
  - id: extract-minute-embeddings
    label: Extract minute embeddings
  - id: evaluate-without-leakage
    label: Evaluate the probe
  - id: inspect-the-embedding-space
    label: Inspect the space
---

This tutorial moves from complete days to short, labelled behaviours. It uses
public HAR datasets with their own preprocessing pipeline, so you do not need
the day files created in Tutorial 01. You need an installed Sensori
repository, network access for the initial downloads and enough disk space for
the source datasets.

## Prepare public datasets

The notebook `tutorials/har_evaluation.ipynb` prepares PAMAP2, RealWorld and WISDM by default. Missing datasets are downloaded from their official release. Each recording is split into 60-second windows with a 30-second overlap, producing an acceleration array (`X.npy`), an activity label for every window (`Y.npy`) and its participant key (`pid.npy`). Capture24 uses the same interface and can be added when required.

```python
from pathlib import Path

from eval_activity_recognition.prepare_all_datasets import prepare_datasets

work_dir = Path("/path/to/har-workspace")
datasets = ("PAMAP2", "RealWorld", "WISDM")

dataset_paths = prepare_datasets(
    work_dir,
    datasets=datasets,
    epoch_len=60,
    overlap=30,
)
```

## Extract minute embeddings

Sensori low-pass filters each window at 5 Hz, resamples it to 10 Hz and passes
the resulting `[600, 3]` signal through the frozen convolutional encoder. The
output is one 512-dimensional embedding per 60-second window. The pretrained
weights are downloaded automatically from Hugging Face.

```python
from eval_activity_recognition.extract_features import extract_embeddings

embedding_paths = extract_embeddings(
    "sensori",
    dataset_paths,
    work_dir / "embeddings",
    batch_size=256,
)
```

A GPU is used when available; otherwise extraction runs on the CPU. Each saved
array has shape `[windows, 512]`, with rows aligned to the corresponding labels
and participant keys.

## Evaluate without leakage

The same participant can contribute many overlapping windows. A random
window-level split would therefore put nearly identical observations on both
sides of the evaluation. The notebook instead keeps every participant wholly
inside one fold.

The regularization strength is chosen by [nested cross-validation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html):
an inner participant-grouped grid search scored by macro-F1, then evaluation on
participants the search never saw. The summary reports macro-F1 and Cohen's κ as
the mean and standard deviation across outer folds.

| Dataset | Macro-F1, mean ± s.d. | Cohen's κ, mean ± s.d. | Selected `C` by fold |
| --- | ---: | ---: | --- |
| PAMAP2 | 0.863 ± 0.060 | 0.868 ± 0.049 | 10; 0.001; 0.01; 1; 10 |
| RealWorld | 0.891 ± 0.039 | 0.863 ± 0.040 | 0.01; 0.01; 0.001; 1; 1 |
| WISDM | 0.846 ± 0.069 | 0.835 ± 0.073 | 0.01; 0.1; 0.01; 0.01; 0.01 |

Mean macro-F1 ranges from 0.846 on WISDM to 0.891 on RealWorld, while mean
Cohen's κ ranges from 0.835 to 0.868 across the three datasets.

All rows use frozen Sensori minute embeddings and five outer folds. `C` was selected
independently inside each outer fold, so its values can vary across folds.

This design tests whether activity labels are linearly accessible from frozen
minute embeddings. It does not fine-tune Sensori, and activity labels are not
harmonized across datasets.

## Inspect the embedding space

The notebook also fits UMAP to the Sensori minute embeddings. Nearby points represent
windows with similar learned features; colour is added afterward from the
activity labels.

<div class="tutorial-figure-grid tutorial-figure-grid-har">
  <figure class="tutorial-figure">
    <img src="{{ '/assets/images/tutorials/har-pamap2-umap.png' | relative_url }}" width="687" height="490" loading="lazy" alt="UMAP of PAMAP2 minute embeddings, coloured by eight activities including walking, sitting and stair use.">
    <figcaption>PAMAP2. Walking, postural activities and stair use occupy distinct but connected regions.</figcaption>
  </figure>
  <figure class="tutorial-figure">
    <img src="{{ '/assets/images/tutorials/har-realworld-umap.png' | relative_url }}" width="688" height="490" loading="lazy" alt="UMAP of RealWorld minute embeddings, coloured by activities including walking, running, sitting and climbing stairs.">
    <figcaption>RealWorld. The map separates locomotion and postural behaviours while retaining within-class variation.</figcaption>
  </figure>
  <figure class="tutorial-figure">
    <img src="{{ '/assets/images/tutorials/har-wisdm-umap.png' | relative_url }}" width="687" height="490" loading="lazy" alt="UMAP of WISDM minute embeddings, coloured by eighteen everyday and sporting activities.">
    <figcaption>WISDM. A broader activity vocabulary produces several compact clusters and overlapping everyday behaviours.</figcaption>
  </figure>
</div>

UMAP is a descriptive view, not a performance estimate: distances and cluster
shapes depend on its settings. Use the participant-grouped linear-probe
metrics—not visual separation—to compare embeddings.

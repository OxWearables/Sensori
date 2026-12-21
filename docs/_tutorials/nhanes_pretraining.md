---
title: Pretrain Sensori on NHANES
permalink: /tutorials/nhanes_pretraining/
subtitle: Pretrains Sensori on about 500 NHANES participants on one GPU and plots the training loss.
order: 2
source_notebook: tutorials/nhanes_pretraining.ipynb
tutorial_previous:
  url: /tutorials/nhanes_extract_embeddings/
  title: Extract Sensori embeddings from raw NHANES recordings
tutorial_next:
  url: /tutorials/nhanes_evaluation/
  title: NHANES evaluation
steps:
  - id: what-you-need
    label: What you need
  - id: pretrain
    label: Pretrain
  - id: training-loss
    label: Training loss
  - id: use-the-checkpoint
    label: Use the checkpoint
---

The released model was pretrained on UK Biobank for 300 epochs. This tutorial
pretrains Sensori from random weights for five epochs on the NHANES
participants of the first Zenodo archive.

## What you need

Download `nhanes_part00.tar` (16.5 GB) from
[Zenodo](https://doi.org/10.5281/zenodo.25455385) and unpack it with
`tar -xf nhanes_part00.tar`, which gives `nhanes/`, one folder per participant.
Install the project with `pip install -e .` from the repository root.

## Pretrain

```bash
python src/main.py mode=pretraining \
  train_data.data_path=/path/to/nhanes train_data.batch_size=10 \
  max_epochs=5 log_every_n_steps=1 checkpoint_interval=5 \
  '~test_data.datasets' '+test_data.datasets={}' \
  hydra.run.dir=nhanes_pretraining
```

Each training example is a pair of days worn for at least 22 hours from one
participant, so only participants with at least two such days are included: 497 in this
archive, 49 steps per epoch. `'~test_data.datasets' '+test_data.datasets={}'`
leaves out the evaluation cohorts that the configuration embeds at checkpoints.
With a batch size of 10, pretraining used approximately 28 GB of GPU memory on
one A100.

## Training loss

`metrics.csv` in the run folder has the loss of every step: the masked
reconstruction loss plus 0.1 × the day-level contrastive loss.

```python
import matplotlib.pyplot as plt
import pandas as pd

metrics = pd.read_csv("nhanes_pretraining/metrics.csv")
steps = metrics.dropna(subset=["train/total_loss_step"])
plt.plot(steps["step"], steps["train/total_loss_step"])
```

<figure class="tutorial-figure">
  <img src="{{ '/assets/images/tutorials/nhanes-pretraining-loss.png' | relative_url }}" width="539" height="353" loading="lazy" alt="Training loss over 245 steps of pretraining on NHANES, falling from 3.8 to about 3.15.">
  <figcaption>Training loss over five epochs on one A100.</figcaption>
</figure>

## Use the checkpoint

The checkpoint in `nhanes_pretraining/checkpoints/` loads with
`sensori.model.load_sensori`. To embed days with it, add
`checkpoint_path=/path/to/checkpoint` to the inference command of the
[previous tutorial]({{ '/tutorials/nhanes_extract_embeddings/' | relative_url }}#calculate-day-level-embeddings).

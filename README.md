# Sensori

*Learning health from a day in motion.*

<a href="https://oxwearables.github.io/Sensori"><img src="docs/assets/images/banner.png" width="700" alt="A day of wrist movement"></a>

----------------

Sensori is a self-supervised foundation model that learns general-purpose
representations of human health and disease directly from 24 hours of raw
tri-axial wrist movement.

This repository provides tools to:

- Pretrain Sensori on new, unlabelled accelerometer datasets.
- Extract day-level health representations using pretrained Sensori weights.
- Evaluate frozen representations on downstream health and activity tasks.

The preprocessing pipeline supports common wrist-accelerometer formats,
including CWA, GT3X, BIN and timestamped CSV files, with optional gzip
compression.

## Installation

Sensori requires Python 3.13. Clone the repository, create an isolated
environment and install the package:

```bash
git clone https://github.com/OxWearables/Sensori.git
cd Sensori

conda create -n sensori python=3.13 pip
conda activate sensori
pip install -e .
```

Model weights are on [Hugging Face](https://huggingface.co/light156/Sensori):
`sensori_pretrained.pt`, the pretrained model,
and `sensori_finetuned.pt`, the model fine-tuned on UK Biobank prevalent diagnoses.

- For a hardware-specific CPU or CUDA build, install PyTorch using the
[official selector](https://pytorch.org/get-started/locally/) before installing
Sensori.

## Usage

To extract day-level embeddings from one raw recording, such as a CWA file,
download the pretrained or fine-tuned model (`sensori_pretrained.pt` or
`sensori_finetuned.pt`) from [Hugging Face](https://huggingface.co/light156/Sensori)
and run, from the repository root:

```bash
python extract_embeddings.py --file /path/to/participant_001.cwa \
  --output /path/to/processed_participants \
  --checkpoint /path/to/model.pt
```

This script preprocesses the recording and computes an embedding for each complete
calendar day with at least 22 hours of wear (change with `--min-wear-hours`).
It excludes five-minute periods classified as non-wear and normalises each day
embedding to unit length. Each recording gets its own folder.

```text
processed_participants/
├── participant_001/
│   ├── day_1.npy
│   ├── wear_1.npy
│   ├── day_2.npy
│   ├── wear_2.npy
│   ├── info.json
│   ├── wear_duration.csv
│   └── day_embeddings.csv
└── participant_002/
    └── ...
```

- `day_<i>.npy`: one calendar day of acceleration, float32 of shape
  (1440, 600, 3): minutes × samples at 10 Hz × axes, in g.
- `wear_<i>.npy`: the number of worn samples in each minute of that day.
- `wear_duration.csv` and `info.json`: wear time per date, and quality-control
  and preprocessing details.
- `day_embeddings.csv`: one row per embedded day, with `day_file`, `date`,
  `wear_hours` and the 768 embedding values `emb_000` … `emb_767`.

> [!IMPORTANT]
> Do not use this script for NHANES. Depending on their firmware, the NHANES
> devices record idle sleep periods in one of two ways, which splits the
> embeddings into two clusters unless the recordings are cleaned (Supplementary
> Note 2.3 of our manuscript). Instead, download the pretrained Sensori day
> embeddings of 13,438 NHANES participants from
> [Zenodo](https://doi.org/10.5281/zenodo.25455385),
> or start from the NHANES preprocessing under
> [Advanced usage](#advanced-usage), which cleans these periods.

## Advanced usage

For your own preprocessing, pretraining or inference on many participants,
follow these steps.

### 1. Prepare input data

Preprocess each recording into one participant folder, with the layout above
but without `day_embeddings.csv`:

```bash
python -m preprocessing.prepare_accelerometry \
  --file /path/to/participant_001.cwa \
  --output /path/to/processed_participants
```

To process NHANES, download the participant archives from the CDC (about
2.5 TB in total; rerun to resume), then preprocess each archive:

```bash
python -m preprocessing.prepare_accelerometry_nhanes --download /path/to/archives
python -m preprocessing.prepare_accelerometry_nhanes \
  --file /path/to/archives/62164.tar.bz2 --output /path/to/nhanes
```

We have released pretrained Sensori day embeddings for 13,438 NHANES 2011–2014
participants and preprocessed data for 5,205 participants aged 43–79 years
on [Zenodo](https://doi.org/10.5281/zenodo.25455385).

### 2. Pretraining

```bash
python src/main.py mode=pretraining \
  train_data.data_path=/path/to/processed_participants \
  '~test_data.datasets' '+test_data.datasets={}'
```

Each training example is a pair of days worn for at least 22 hours from one
participant, so participants need at least two such days. The defaults are in
[`config/config.yaml`](config/config.yaml); for example, set
`train_data.batch_size` (participants per GPU and step), `max_epochs` and
`device_num` (GPUs) on the command line. To embed cohorts at each checkpoint,
list them in `test_data.datasets` as for inference.

### 3. Inference

```bash
python src/main.py mode=inference \
  '~test_data.datasets' "+test_data.datasets={cohort: '/path/to/processed_participants'}"
```

This embeds every day worn for at least 22 hours with `sensori_pretrained.pt`,
which is downloaded automatically. To use other weights, add
`checkpoint_path=/path/to/sensori_finetuned.pt` or a checkpoint saved by
pretraining.

Cohort inference uses all five-minute periods, including those classified
as non-wear, and saves day embeddings without normalising them to unit length.

Inference supports four outputs, chosen with `test_data.output`:

| `test_data.output` | Saved for each day | File |
| --- | --- | --- |
| `embedding` (default) | The day embedding (768) | `cohort_embs.npy` |
| `1min` | The CNN features of each minute (1440 × 512) | `cohort_1min.npy` |
| `pre_token` | The Transformer input: 288 five-minute tokens (288 × 768) | `cohort_pre_token.npy` |
| `post_token` | The Transformer output (288 × 768) | `cohort_post_token.npy` |

## Tutorials

| Notebook | What it does | Walkthrough |
| --- | --- | --- |
| [`nhanes_extract_embeddings.ipynb`](tutorials/nhanes_extract_embeddings.ipynb) | Preprocesses the raw recordings of two NHANES participants, embeds their days and compares the embeddings with the released ones | [Extract Sensori embeddings from raw NHANES recordings](https://oxwearables.github.io/Sensori/tutorials/nhanes_extract_embeddings/) |
| [`nhanes_pretraining.ipynb`](tutorials/nhanes_pretraining.ipynb) | Pretrains Sensori on about 500 NHANES participants on one GPU and plots the training loss | [Pretrain Sensori on NHANES](https://oxwearables.github.io/Sensori/tutorials/nhanes_pretraining/) |
| [`nhanes_evaluation.ipynb`](tutorials/nhanes_evaluation.ipynb) | Evaluates day-level embeddings on public NHANES health and physical function outcomes | [NHANES evaluation](https://oxwearables.github.io/Sensori/tutorials/nhanes_evaluation/) |
| [`har_evaluation.ipynb`](tutorials/har_evaluation.ipynb) | Evaluates minute-level embeddings on public HAR datasets | [Human activity recognition (HAR) evaluation](https://oxwearables.github.io/Sensori/tutorials/har_evaluation/) |

## Getting help

If something is hard to run or understand, please
[open an issue](https://github.com/OxWearables/Sensori/issues); we are happy to
help. AI agents can also be useful for exploring the code or adapting it to
your own data.

## Acknowledgements

We thank the participants of the UK Biobank, the China Kadoorie Biobank, the English
Longitudinal Study of Ageing and the National Health and Nutrition Examination
Survey, whose contributions made this research possible. We acknowledge support
from the Nuffield Department of Population Health, the Wellcome Trust and the
Pioneer Centre for SMARTbiomed.

## Citation

If you find this paper or code useful in your research, please consider citing
our [paper](https://arxiv.org/abs/2608.29494):

```bibtex
@misc{wang2026learning,
  title         = {Learning Human Health and Diseases from 24-hour Wrist Movement},
  author        = {Wang, Yong and McGagh, Dylan and Broomberg, Katya and Zhang, Zizheng and Carter, Jonathan and Naushad, Junayed and Brocklebank, Laura and Sun, Yang and Nicholson, George and Sun, Dianjianyi and Yu, Canqing and Lv, Jun and Barnard, Maxim and Lam, Hubert and Steptoe, Andrew and Eyre, David W. and Li, Liming and Chen, Zhengming and Wray, Naomi and Denaxas, Spiros and Collins, Gary S. and Du, Huaidong and Doherty, Aiden and Yuan, Hang},
  year          = {2026},
  eprint        = {2608.29494},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2608.29494}
}
```

## Licence

Sensori is available under the [Academic Use Licence](LICENSE.md), which permits
internal academic, non-commercial research subject to its conditions. For
commercial use, contact Oxford University Innovation as described in the
licence.

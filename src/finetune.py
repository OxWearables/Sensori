"""Fine-tune Sensori's Transformer on prevalent UKB diagnoses from the pre_token cache (CNN and projection frozen).

    python -m sensori.finetune out_dir=runs/seed0 seed=0    # options in config/config_finetune.yaml

Writes config.yaml, metrics.jsonl (per epoch), model.pt (encoder and readout, LoRA merged) and the day embeddings of
every cached cohort, embeddings/<cohort>_embs.npy (UKB training cohort also as sft_train and sft_val), to out_dir.
epochs=0 exports the pretrained embeddings.
"""

import json
import math
import time
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from sklearn.metrics import roc_auc_score
from torch.nn.utils import parametrize
from torch.utils.data import DataLoader, Dataset

from eval.cohort import _build_diagnosis_target, _load_caliber_outcomes, _participant_timing
from sensori.model import load_sensori


def prevalent_labels(eids, cfg):
    """0/1 prevalent diagnosis, participants x diseases (or organ groups), from the UKB tables of the data registry."""
    ukb, lists = cfg.data_registry.ukb, Path(cfg.disease_lists)
    people = pd.read_csv(ukb.tabular_path, usecols=['eid', 'death_date', 'start_device_wear'], dtype={'eid': str})
    timing = _participant_timing(people.set_index('eid').reindex(eids))
    dates = _load_caliber_outcomes(ukb.caliber_outcome_path, timing.index)
    diseases = (lists / 'disease_targets_diagnosis.txt').read_text().strip().strip('[]').split(',')
    labels = pd.concat({d: _build_diagnosis_target(timing, dates, d)['diagnosis'] for d in diseases}, axis=1)
    labels = labels.astype(np.float32)
    if cfg.target == 'organ':
        group = pd.read_csv(lists / 'disease_categories.csv').set_index('disease')['group'].reindex(diseases)
        labels = labels.T.groupby(group).max().T
    return labels


class CachedDays(Dataset):
    """An item is a batch: an array of row numbers of the memory-mapped cache."""

    def __init__(self, path):
        self.path, self.tokens = path, None

    def __getitem__(self, rows):
        if self.tokens is None:  # opened in each worker
            self.tokens = np.load(self.path, mmap_mode='r')
        rows = np.sort(rows)
        return torch.from_numpy(rows), torch.from_numpy(self.tokens[rows])


def loader(path, rows, batch_days, generator=None):
    """Batches in row order, or shuffled (full batches only) with a generator."""
    if generator is not None:
        rows = rows[torch.randperm(len(rows), generator=generator).numpy()]
        rows = rows[:len(rows) // batch_days * batch_days]
    batches = [rows[i:i + batch_days] for i in range(0, len(rows), batch_days)]
    return DataLoader(CachedDays(path), sampler=batches, batch_size=None, num_workers=8, pin_memory=True,
                      prefetch_factor=4)


class DiseaseModel(nn.Module):
    """Encoder, L2-normalised mean of its outputs (the day embedding) and a linear readout."""

    def __init__(self, encoder, n_targets):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(encoder.layer_norm.normalized_shape[0], n_targets)

    def embed(self, tokens):
        return F.normalize(self.encoder(tokens).mean(dim=1).float(), dim=-1)

    def forward(self, tokens):
        return self.head(self.embed(tokens)).float()


class LoRA(nn.Module):
    """W + B A of rank r; B starts at zero, A as in peft."""

    def __init__(self, weight, rank):
        super().__init__()
        out_features, in_features = weight.shape
        self.A = nn.Parameter(torch.empty(rank, in_features, device=weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(out_features, rank, device=weight.device))

    def forward(self, weight):
        return weight + self.B @ self.A


def lora_targets(encoder):
    """Attention q,k,v and output, FFN in and out, of every layer."""
    for layer in encoder.layers:
        yield from ((layer.self_attn, 'in_proj_weight'), (layer.self_attn.out_proj, 'weight'),
                    (layer.linear1, 'weight'), (layer.linear2, 'weight'))


@torch.no_grad()
def embed_cohort(model, path, batch_days):
    """{eid: (days, 768)} day embeddings of a cached cohort, as eval/cohort.py reads them."""
    model.eval()
    days = pd.read_csv(str(path).replace('.npy', '_days.csv'), dtype={'participant': str})
    codes, eids = pd.factorize(days['participant'])
    with torch.autocast('cuda', dtype=torch.bfloat16):
        values = torch.cat([model.embed(tokens.to('cuda', non_blocking=True).float()).cpu()
                            for _, tokens in loader(path, np.arange(len(codes)), 2 * batch_days)]).numpy()
    return dict(zip(eids, np.split(values, np.flatnonzero(np.diff(codes)) + 1)))  # a participant's rows are contiguous


@hydra.main(version_base=None, config_path=str(Path(__file__).resolve().parents[1] / 'config'),
            config_name='config_finetune')
def main(cfg: DictConfig) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_config = OmegaConf.to_container(cfg, resolve=True)
    OmegaConf.save(run_config, out_dir / 'config.yaml')
    torch.backends.cuda.matmul.allow_tf32 = True

    # Data: participant of every cached day, a random val_fraction of participants (split_seed) for validation,
    # labels, and day weights 1/n_i (every participant counts once).
    cache = Path(cfg.cache_dir) / 'ukb100k_train_pre_token.npy'
    days = pd.read_csv(Path(cfg.cache_dir) / 'ukb100k_train_pre_token_days.csv', dtype={'participant': str})
    codes, eids = pd.factorize(days['participant'])
    rng = np.random.default_rng(cfg.split_seed)
    val = np.isin(np.arange(len(eids)), rng.choice(len(eids), round(cfg.val_fraction * len(eids)), replace=False))
    train = ~val
    train_rows, val_rows = np.flatnonzero(train[codes]), np.flatnonzero(val[codes])
    labels = prevalent_labels(eids, cfg)
    cases = labels.to_numpy()[train].sum(axis=0)
    pos_weight = np.ones_like(cases) if cfg.pos_weight == 'none' else (train.sum() - cases) / np.maximum(cases, 1)
    Y, day_weight, pos_weight = (torch.as_tensor(x, dtype=torch.float32, device='cuda')
                                 for x in (labels.to_numpy(), 1 / np.bincount(codes), pos_weight))
    code_of_row = torch.as_tensor(codes, device='cuda')

    def loss_of(logits, people):  # BCE averaged over targets, then the weighted mean over days
        loss = F.binary_cross_entropy_with_logits(logits, Y[people], pos_weight=pos_weight, reduction='none')
        return (loss.mean(dim=1) * day_weight[people]).sum() / day_weight[people].sum()

    # Model: checkpoint encoder plus readout; with lora_rank, only adapters, final LayerNorm and readout train.
    encoder = load_sensori(cfg.checkpoint).encoder
    torch.manual_seed(cfg.seed)
    model = DiseaseModel(encoder, labels.shape[1]).to('cuda')
    if cfg.lora_rank:
        model.encoder.requires_grad_(False)
        for module, name in lora_targets(model.encoder):
            parametrize.register_parametrization(module, name, LoRA(getattr(module, name), cfg.lora_rank))
        model.encoder.layer_norm.requires_grad_(True)
    step_model = torch.compile(model)  # training forward only; validation runs uncompiled

    # AdamW (lr encoder, head_lr readout); linear warmup, then cosine decay to zero.
    steps_per_epoch = len(train_rows) // cfg.batch_days
    steps = cfg.epochs * steps_per_epoch
    warmup = max(1, round(cfg.warmup * steps))
    optimizer = torch.optim.AdamW([{'params': [p for p in model.encoder.parameters() if p.requires_grad], 'lr': cfg.lr},
                                   {'params': list(model.head.parameters()), 'lr': cfg.head_lr}])
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: (s + 1) / warmup if s < warmup else
                                                 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, steps - warmup))))
    generator = torch.Generator().manual_seed(cfg.seed)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        started, total = time.time(), 0.0
        for rows, tokens in loader(cache, train_rows, cfg.batch_days, generator):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = step_model(tokens.to('cuda', non_blocking=True).float())
            loss = loss_of(logits, code_of_row[rows.to('cuda')])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            total += loss.item()
        record = {'epoch': epoch, 'train_loss': total / steps_per_epoch, 'lr': schedule.get_last_lr()[0],
                  'days_per_second': steps_per_epoch * cfg.batch_days / (time.time() - started)}

        # Validation: the same loss without dropout, and the AUROC of each participant's mean daily probability.
        model.eval()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            logits = torch.cat([model(tokens.to('cuda', non_blocking=True).float())
                                for _, tokens in loader(cache, val_rows, cfg.batch_days)])
        people = codes[val_rows]
        record['val_loss'] = loss_of(logits, torch.as_tensor(people, device='cuda')).item()
        probability = pd.DataFrame(1 / (1 + np.exp(-logits.cpu().numpy()))).groupby(people).mean()
        y = labels.to_numpy()[probability.index]
        auroc = {name: roc_auc_score(y[:, j], probability[j]) if 0 < y[:, j].sum() < len(y) else float('nan')
                 for j, name in enumerate(labels.columns)}
        record |= {'val_macro_auroc': float(np.nanmean(list(auroc.values()))), 'val_auroc': auroc}
        print(json.dumps({key: value for key, value in record.items() if key != 'val_auroc'}))
        with open(out_dir / 'metrics.jsonl', 'a') as f:
            f.write(json.dumps(record) + '\n')

    if cfg.lora_rank:  # merge W + B A, so model.pt holds a plain encoder
        for module, name in lora_targets(model.encoder):
            parametrize.remove_parametrizations(module, name, leave_parametrized=True)
    torch.save({'config': run_config, 'targets': list(labels.columns), 'state_dict': model.state_dict()},
               out_dir / 'model.pt')

    # Day embeddings of every cached cohort; sft_train and sft_val are the probes' fitting and scoring sets.
    (out_dir / 'embeddings').mkdir(exist_ok=True)
    for path in sorted(Path(cfg.cache_dir).glob('*_pre_token.npy')):
        cohort, embeddings = path.name.removesuffix('_pre_token.npy'), embed_cohort(model, path, cfg.batch_days)
        np.save(out_dir / f'embeddings/{cohort}_embs.npy', embeddings, allow_pickle=True)
        if cohort == 'ukb100k_train':
            for name, mask in (('sft_train', train), ('sft_val', val)):
                subset = {eid: embeddings[eid] for eid in eids[mask]}
                np.save(out_dir / f'embeddings/{name}_embs.npy', subset, allow_pickle=True)


if __name__ == '__main__':
    main()

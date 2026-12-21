import csv
import logging
import math
from pathlib import Path

import numpy as np
import pytorch_lightning as L
import torch
from omegaconf import OmegaConf
from torch.optim.lr_scheduler import LambdaLR

from sensori.losses import info_nce, local_logits, masked_logits, pair_contrastive_logits
from sensori.model import Sensori
from sensori.transforms import augment

log = logging.getLogger(__name__)


class SensoriModule(L.LightningModule):
    """Pretraining (training_step) and day-embedding export, saved as each validation loader completes.

    Each cohort of test_data.datasets is saved as <run>/embeddings/<cohort>_embs.npy in inference and as
    <run>/embeddings/epoch_<N>/<cohort>_embs.npy in pretraining; <run> is the trainer's default_root_dir.
    """

    CHECKPOINT_HYPER_PARAMS_KEY = 'config'  # Lightning's checkpoint key for save_hyperparameters

    def __init__(self, cfg, model=None):
        super().__init__()
        # Save the resolved configuration in checkpoints so load_sensori can rebuild the model.
        self.save_hyperparameters(OmegaConf.to_container(cfg, resolve=True))
        self.cfg = cfg
        self.model = model  # None: built in configure_model

    def on_validation_epoch_start(self):
        dataloader_count = len(self.trainer.val_dataloaders)
        self.embedding_batches = [[] for _ in range(dataloader_count)]
        self.embedding_keys = [[] for _ in range(dataloader_count)]
        self.output = self.cfg.test_data.get('output', 'embedding')
        self.writers = {}  # dataloader index -> (memmap, row of each (participant index, day_id))

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        embeddings = self.model(batch['data'], output=self.output)
        if self.output == '1min':  # (days * minutes, 1, conv_dim) -> (days, minutes, conv_dim)
            embeddings = embeddings.reshape(len(batch['data']), -1, embeddings.size(-1))
        keys = torch.stack((batch['participant_index'], batch['day_id']), dim=1)

        if self.trainer.world_size > 1:
            embeddings = self.all_gather(embeddings).flatten(0, 1)
            keys = self.all_gather(keys).flatten(0, 1)

        if self.trainer.is_global_zero:
            if self.output == 'embedding':
                self.embedding_batches[dataloader_idx].append(embeddings.float().cpu().numpy())
                self.embedding_keys[dataloader_idx].append(keys.cpu().numpy())
            else:
                self._write_rows(dataloader_idx, embeddings, keys)

        if batch_idx + 1 == self.trainer.num_val_batches[dataloader_idx]:
            if self.trainer.is_global_zero:
                if self.output == 'embedding':
                    self._save_embeddings(dataloader_idx)
                else:
                    self.writers.pop(dataloader_idx)[0].flush()
            # All ranks finish this cohort before starting the next one.
            self.trainer.strategy.barrier('cohort embeddings saved')

    def _output_path(self, dataloader_idx):
        folder = Path(self.trainer.default_root_dir) / 'embeddings'
        if self.cfg.mode == 'pretraining':
            folder /= f'epoch_{self.current_epoch}'
        suffix = 'embs' if self.output == 'embedding' else self.output
        path = folder / f'{list(self.cfg.test_data.datasets)[dataloader_idx]}_{suffix}.npy'
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _write_rows(self, dataloader_idx, values, keys):
        """Write a batch into its cohort's float16 file at the rows of its days (dataset order: participant, day)."""
        if dataloader_idx not in self.writers:
            dataset = self.trainer.val_dataloaders[dataloader_idx].dataset
            path = self._output_path(dataloader_idx)
            array = np.lib.format.open_memmap(path, mode='w+', dtype=np.float16,
                                              shape=(len(dataset), *values.shape[1:]))
            with open(path.with_name(f'{path.stem}_days.csv'), 'w', newline='') as handle:
                csv.writer(handle).writerows([('participant', 'day_id'),
                                              *((dataset.participant_ids[p], d) for p, d, _ in dataset.samples)])
            rows = {(p, d): row for row, (p, d, _) in enumerate(dataset.samples)}
            self.writers[dataloader_idx] = (array, rows)
            log.info('Writing %s: %d days of %s', path, len(dataset), tuple(values.shape[1:]))
        array, rows = self.writers[dataloader_idx]
        array[[rows[tuple(key)] for key in keys.tolist()]] = values.to(torch.float16).cpu().numpy()

    def _save_embeddings(self, dataloader_idx):
        embeddings = np.concatenate(self.embedding_batches[dataloader_idx])
        keys = np.concatenate(self.embedding_keys[dataloader_idx])
        self.embedding_batches[dataloader_idx].clear()
        self.embedding_keys[dataloader_idx].clear()

        # Sort by (participant, day) and drop the repeated days DistributedSampler pads with.
        keys, first = np.unique(keys, axis=0, return_index=True)
        embeddings = embeddings[first]

        # Each participant's days are now contiguous.
        participant_indices = keys[:, 0]
        starts = np.flatnonzero(np.diff(participant_indices, prepend=-1))
        participant_ids = self.trainer.val_dataloaders[dataloader_idx].dataset.participant_ids
        grouped = {
            participant_ids[participant_indices[start]]: days
            for start, days in zip(starts, np.split(embeddings, starts[1:]))
        }

        save_path = self._output_path(dataloader_idx)
        np.save(save_path, grouped)
        log.info('Saved embeddings to: %s; participants=%d; days=%d', save_path, len(grouped), len(embeddings))

    def on_after_batch_transfer(self, batch, dataloader_idx):
        # Each day independently. Validation and inference stay unaugmented unless test_data.augmentation is set.
        augmentation = self.cfg.train_data.augmentation if self.training else self.cfg.test_data.get('augmentation')
        if augmentation is not None:
            batch['data'] = augment(batch['data'], augmentation)
        return batch

    def configure_model(self):
        if self.model is None:  # training builds a fresh model; inference passes the loaded one in
            self.model = Sensori(self.cfg)
        # Some inference checkpoints omit the compile setting. Use the run's setting in that case.
        if torch.cuda.is_available() and self.model.cfg.get('model_compile', self.cfg.model_compile):
            self.model.feat_encoder.compile(dynamic=False)
        # Freeze the head of a loss with weight 0: it gets no gradient, which DDP would wait for, and AdamW skips it.
        for weight, head in (
            (self.cfg.contrastive_weight, self.model.contrastive_projection),
            (self.cfg.local_weight, self.model.local_projection),
        ):
            head.requires_grad_(weight > 0)

    def training_step(self, batch):
        cfg = self.cfg

        # Adjacent rows are two days from one participant, for both contrastive losses.
        days = batch['data']
        encoded, tokens, masked = self.model(days)  # masked: (days, masked tokens) indices
        positions = masked.unsqueeze(-1).expand(-1, -1, tokens.size(-1))
        # Activity from augmented days: per-minute magnitude SD (g), averaged over each token's minutes.
        with torch.no_grad():
            minute_activity = torch.linalg.vector_norm(days, dim=-1).std(dim=-1)  # (days, minutes)
            activity = minute_activity.unflatten(1, (-1, cfg.minutes_per_token)).mean(dim=-1)

        # Compare each masked prediction with its unmasked target and other masked positions' targets.
        # Optional activity weights are normalised to mean 1 over each day's masked tokens.
        weights = None
        if cfg.activity_weighted_masked_loss:
            weights = activity.gather(1, masked) + 1e-6
            weights = (weights / weights.mean(dim=1, keepdim=True)).flatten()
        token_logits, token_positives = masked_logits(
            self.model.masked_projection(encoded.gather(1, positions)), tokens.gather(1, positions),
            cfg.n_negatives, cfg.masked_logit_temp,
        )
        masked_loss, masked_top1 = info_nce(token_logits, token_positives, weights)
        total_loss = masked_loss
        metrics = {'train/masking_loss': masked_loss, 'train/masking_accuracy': masked_top1}

        # Each auxiliary loss is computed and logged only when its weight is positive; with weight 0 its head is
        # frozen in configure_model.
        # Day-level contrast uses mean-pooled masked sequences; gather across ranks with pairs still adjacent.
        if cfg.contrastive_weight > 0:
            day_embeddings = self.model.contrastive_projection(encoded.mean(dim=1))
            if self.trainer.world_size > 1:
                day_embeddings = self.all_gather(day_embeddings, sync_grads=True).flatten(0, 1)
            day_logits, day_positives = pair_contrastive_logits(day_embeddings, cfg.contrastive_logit_temp)
            contrastive_loss, contrastive_top1 = info_nce(day_logits, day_positives)
            total_loss = total_loss + contrastive_loss * cfg.contrastive_weight
            metrics |= {'train/contrastive_loss': contrastive_loss, 'train/contrastive_top1': contrastive_top1}

        # Local contrast uses unmasked pre-Transformer tokens from this rank (see local_logits).
        if cfg.local_weight > 0:
            local_tokens = self.model.local_projection(tokens)
            anchor_logits, anchor_positives, _ = local_logits(local_tokens, activity, cfg.local_logit_temp)
            if len(anchor_logits):
                local_loss, local_top1 = info_nce(anchor_logits, anchor_positives)
            else:  # small or inactive batches can leave no anchor
                local_loss = local_tokens.sum() * 0
                local_top1 = local_loss.detach()
            total_loss = total_loss + local_loss * cfg.local_weight
            metrics |= {'train/local_loss': local_loss, 'train/local_top1': local_top1}

        metrics = {'train/total_loss': total_loss} | metrics
        # Not synced across GPUs, to avoid a per-step all-reduce. Logged values are rank 0's, whose epoch means are
        # close to the all-rank means; gradient norms are identical on every rank after DDP.
        self.log_dict(metrics, on_epoch=True, prog_bar=True, batch_size=len(days))

        return total_loss

    def on_train_epoch_end(self):
        metrics = self.trainer.callback_metrics
        if self.trainer.is_global_zero:
            names = ['total_loss', 'masking_loss', 'masking_accuracy']
            for loss, weight in (('contrastive', self.cfg.contrastive_weight), ('local', self.cfg.local_weight)):
                if weight > 0:  # logged only when computed
                    names += [f'{loss}_loss', f'{loss}_top1']
            names += ['grad_norm', 'grad_norm_cnn', 'grad_norm_transformer']
            summary = ' '.join(f'{name}={metrics[f"train/{name}_epoch"].item():.4f}' for name in names)
            log.info('Epoch %d complete; step=%d; %s', self.current_epoch + 1, self.global_step, summary)

    def on_before_optimizer_step(self, _optimizer):
        # Norms before clipping, for the CNN and the Transformer.
        for part, module in (('cnn', self.model.feat_encoder), ('transformer', self.model.encoder)):
            grads = [parameter.grad for parameter in module.parameters() if parameter.grad is not None]
            self.log(f'train/grad_norm_{part}', torch.nn.utils.get_total_norm(grads), on_epoch=True)
        # Clip here: clip_grad_norm_ also returns the total norm before clipping, which is logged. One factor, set by
        # the total norm, scales every gradient.
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.cfg.max_grad_norm)
        self.log('train/grad_norm', grad_norm, on_epoch=True, prog_bar=True)

    def configure_optimizers(self):
        """AdamW with linear warmup, a stable LR and optional 1-sqrt cooldown, measured in optimizer steps."""
        decay_parameters, no_decay_parameters = [], []
        for name, parameter in self.model.named_parameters():
            if parameter.requires_grad:
                # Biases and normalisation weights are not decayed.
                no_decay = name.endswith('bias') or 'norm' in name
                group = no_decay_parameters if no_decay else decay_parameters
                group.append(parameter)

        optimizer = torch.optim.AdamW(
            [
                {'params': decay_parameters},
                {'params': no_decay_parameters, 'weight_decay': 0.0},
            ],
            lr=self.cfg.learning_rate,
            betas=(0.9, 0.98),
            eps=1e-8,
            weight_decay=1e-2,
            fused=self.device.type == 'cuda' and self.trainer.precision != '16-mixed',
        )

        warmup_steps = self.cfg.warmup_steps
        cooldown_start_step = self.cfg.lr_cooldown_start_step
        cooldown_steps = self.cfg.lr_cooldown_steps

        # A bad cooldown would otherwise only surface mid-run.
        if cooldown_start_step is not None:
            if cooldown_steps <= 0:
                raise ValueError('lr_cooldown_steps must be positive when cooldown is enabled.')
            if cooldown_start_step < warmup_steps:
                raise ValueError('lr_cooldown_start_step must not precede the end of LR warmup.')

        def _lr_adjuster(step):
            if warmup_steps > 0 and step < warmup_steps:
                return (step + 1) / warmup_steps
            if cooldown_start_step is None or step <= cooldown_start_step:
                return 1.0

            # (1 - sqrt) cooldown to zero, as in Hägele et al. (2024).
            return 1.0 - math.sqrt(min((step - cooldown_start_step) / cooldown_steps, 1.0))

        lr_scheduler = LambdaLR(optimizer, lr_lambda=_lr_adjuster)
        if self.trainer.is_global_zero:
            log.info('Numerics: precision=%s; float32_matmul_precision=%s; fused_adamw=%s; cudnn_tf32=%s',
                     self.trainer.precision, torch.get_float32_matmul_precision(), optimizer.defaults['fused'],
                     torch.backends.cudnn.allow_tf32)
            log.info('LR schedule: total_steps=%s; warmup_steps=%d; cooldown_start_step=%s; cooldown_steps=%s',
                     self.trainer.estimated_stepping_batches, warmup_steps, cooldown_start_step, cooldown_steps)
        return [optimizer], [{'scheduler': lr_scheduler, 'name': 'learning_rate', 'interval': 'step'}]

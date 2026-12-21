import os
from pathlib import Path

import hydra
import pytorch_lightning as L
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from pytorch_lightning import seed_everything
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint, ModelSummary, TQDMProgressBar
from pytorch_lightning.loggers import CSVLogger, WandbLogger

from sensori.datasets import SensoriDataModule
from sensori.lightning_modules import SensoriModule
from sensori.model import load_sensori


@hydra.main(version_base=None, config_path='../config', config_name='config')
def main(cfg: DictConfig) -> None:
    if cfg.mode not in ('pretraining', 'inference'):
        raise ValueError(f"mode must be 'pretraining' or 'inference', got {cfg.mode!r}.")

    # Configure expandable segments before the first CUDA allocation.
    os.environ.setdefault('PYTORCH_ALLOC_CONF', 'expandable_segments:True')
    seed_everything(cfg.seed, workers=True)  # workers=True: distinct day pairs per worker and rank
    torch.set_float32_matmul_precision('high')  # cuDNN TF32 stays disabled (model.py)
    # Store logs, checkpoints and embeddings under Hydra's run directory.
    run_dir = Path(HydraConfig.get().runtime.output_dir)
    data = SensoriDataModule(cfg)

    if cfg.mode == 'inference':
        if not cfg.test_data.datasets:
            raise ValueError("Set test_data.datasets to the cohorts to embed: '+test_data.datasets={name: /path}'.")
        model = load_sensori(cfg.checkpoint_path)
        precision = '32-true'
        if torch.cuda.is_available():
            precision = cfg.inference_precision or model.cfg.get('precision', cfg.precision)
        trainer = L.Trainer(devices=cfg.device_num, precision=precision, logger=False, default_root_dir=run_dir)
        trainer.validate(SensoriModule(cfg, model=model), datamodule=data)
        return

    wandb_logger = WandbLogger(
        project='sensori',
        name=f'{cfg.exp_name}_{run_dir.name}',
        mode=cfg.wandb_mode,
        save_dir=cfg.log_dir,
    )

    model = SensoriModule(cfg)

    callbacks = [
        LearningRateMonitor(),
        ModelSummary(max_depth=2),
        TQDMProgressBar(refresh_rate=cfg.log_every_n_steps),
        ModelCheckpoint(
            dirpath=run_dir / 'checkpoints',
            # Avoid '=' in filenames to simplify Hydra checkpoint_path overrides.
            filename='sensori-epoch{epoch}-step{step:05d}',  # the plain epoch number, as in the embedding exports
            auto_insert_metric_name=False,
            save_top_k=-1,
            every_n_epochs=cfg.checkpoint_interval,
            # Save at training epoch end, independently of embedding exports.
            save_on_train_epoch_end=True,
        ),
    ]

    # Multi-GPU runs use DDP: Lightning's default strategy for devices > 1.
    trainer = L.Trainer(
        max_epochs=cfg.max_epochs,
        devices=cfg.device_num,
        precision=cfg.precision,
        callbacks=callbacks,
        logger=[wandb_logger, CSVLogger(run_dir, name='', version='')],  # CSV: <run_dir>/metrics.csv
        log_every_n_steps=cfg.log_every_n_steps,
        check_val_every_n_epoch=cfg.checkpoint_interval,
        limit_val_batches=1.0 if cfg.test_data.datasets else 0,
        num_sanity_val_steps=0,
        default_root_dir=run_dir,
    )
    trainer.fit(model, datamodule=data, ckpt_path=cfg.checkpoint_path)


if __name__ == '__main__':
    main()

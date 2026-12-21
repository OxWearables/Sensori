"""src/main.py: a pretraining run from the command line, as the pretraining tutorial starts it."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONV = '[' + ','.join(['[8,10,5]', *['[8,3,2]'] * 3, '[8,2,2]', *['[8,3,2]'] * 2]) + ']'  # one vector per minute
TINY = ['model_compile=false', 'dropout=0.0', 'encoder_dim=16', 'encoder_attention_heads=2', 'encoder_ffn_dim=32',
        'encoder_layers=1', f'conv_layer_config={CONV}']


def test_pretraining_writes_the_loss_of_every_step_to_metrics_csv(tmp_path):
    rng = np.random.default_rng(0)
    for participant in range(4):
        folder = tmp_path / 'data' / f'p{participant}'
        folder.mkdir(parents=True)
        for day in (1, 2):
            np.save(folder / f'day_{day}.npy', rng.normal(0, 0.3, (1440, 600, 3)).astype(np.float32))
    run = tmp_path / 'run'

    subprocess.run(
        [sys.executable, str(ROOT / 'src' / 'main.py'), 'mode=pretraining', f'train_data.data_path={tmp_path / "data"}',
         'train_data.batch_size=2', 'train_data.num_workers=0', 'min_wear_hours=0', 'max_epochs=1',
         'log_every_n_steps=1', 'checkpoint_interval=1', '~test_data.datasets', '+test_data.datasets={}', *TINY,
         f'hydra.run.dir={run}'],
        check=True, cwd=tmp_path, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''},
    )

    metrics = pd.read_csv(run / 'metrics.csv')
    steps = metrics.dropna(subset=['train/total_loss_step'])
    assert steps['step'].tolist() == [0, 1]  # 4 participants, 2 per step
    assert np.isfinite(steps['train/total_loss_step']).all()
    assert len(list((run / 'checkpoints').glob('*.ckpt'))) == 1

"""SensoriModule: training losses and their logging, gradient norms, embedding exports and checkpoints."""

import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import pytorch_lightning as L
import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

import sensori.lightning_modules as lightning_modules
from sensori.lightning_modules import SensoriModule
from sensori.losses import info_nce, pair_contrastive_logits
from sensori.model import load_sensori

CONFIG_DIR = Path(__file__).resolve().parents[1] / 'config'
CONV = [[8, 10, 5], [8, 3, 2], [8, 3, 2], [8, 3, 2], [8, 2, 2], [8, 3, 2], [8, 3, 2]]
PARTICIPANTS, MINUTES, MINUTES_PER_TOKEN, DIM = 8, 20, 2, 8  # enough days for local-loss negatives
WEIGHTS = [(0, 0), (0.1, 0), (0, 0.1), (0.1, 0.1)]  # (contrastive_weight, local_weight)


class StubModel(torch.nn.Module):
    """Stands in for Sensori: random encodings and tokens behind the real heads' interface."""

    def __init__(self):
        super().__init__()
        self.masked_projection = torch.nn.Linear(DIM, DIM)
        self.contrastive_projection = torch.nn.Linear(DIM, DIM)
        self.local_projection = torch.nn.Linear(DIM, DIM)

    def forward(self, days):
        tokens = torch.randn(len(days), MINUTES // MINUTES_PER_TOKEN, DIM)
        masked = torch.arange(6).repeat(len(days), 1)  # (days, masked tokens) indices
        return tokens + 0.1 * torch.randn_like(tokens), tokens, masked


def make_module(contrastive_weight, local_weight, activity_weighted=True):
    cfg = OmegaConf.create({
        'minutes_per_token': MINUTES_PER_TOKEN, 'activity_weighted_masked_loss': activity_weighted,
        'n_negatives': 3, 'masked_logit_temp': 0.1, 'contrastive_weight': contrastive_weight,
        'contrastive_logit_temp': 0.1, 'local_weight': local_weight, 'local_logit_temp': 0.1,
    })
    return SensoriModule(cfg, model=StubModel())


@pytest.mark.parametrize(('contrastive_weight', 'local_weight'), WEIGHTS)
def test_training_step_runs_and_logs_only_weighted_losses(monkeypatch, contrastive_weight, local_weight):
    torch.manual_seed(0)
    module = make_module(contrastive_weight, local_weight)
    module._trainer = SimpleNamespace(world_size=1)
    logged = {}
    module.log_dict = lambda metrics, **_: logged.update(metrics)
    calls = {'contrastive': 0, 'local': 0}
    for name, function in (('contrastive', 'pair_contrastive_logits'), ('local', 'local_logits')):
        real = getattr(lightning_modules, function)

        def counted(*args, _real=real, _name=name):
            calls[_name] += 1
            return _real(*args)

        monkeypatch.setattr(lightning_modules, function, counted)
    days = torch.rand(2 * PARTICIPANTS, MINUTES, 600, 3)  # similar activity everywhere: many local anchors

    total_loss = module.training_step({'data': days})
    total_loss.backward()

    assert calls == {'contrastive': int(contrastive_weight > 0), 'local': int(local_weight > 0)}
    expected = {'train/total_loss', 'train/masking_loss', 'train/masking_accuracy'}
    expected |= {'train/contrastive_loss', 'train/contrastive_top1'} if contrastive_weight > 0 else set()
    expected |= {'train/local_loss', 'train/local_top1'} if local_weight > 0 else set()
    assert logged.keys() == expected
    for loss, weight in (('contrastive', contrastive_weight), ('local', local_weight)):
        head = getattr(module.model, f'{loss}_projection')
        assert (head.weight.grad is not None) == (weight > 0)
    expected = logged['train/masking_loss'] + sum(
        weight * logged[f'train/{loss}_loss']
        for loss, weight in (('contrastive', contrastive_weight), ('local', local_weight))
        if weight > 0
    )
    torch.testing.assert_close(logged['train/total_loss'], expected)
    assert logged['train/total_loss'] is total_loss
    if local_weight > 0:
        assert logged['train/local_loss'] > 0  # the batch has anchors, so this is not the empty-batch zero


def test_activity_weights_follow_masked_token_activity_with_unit_mean_per_day(monkeypatch):
    calls = []

    def recorded(logits, positive, weight=None):
        calls.append((logits.detach(), positive, weight))
        return info_nce(logits, positive, weight)

    monkeypatch.setattr(lightning_modules, 'info_nce', recorded)
    days = torch.rand(2 * PARTICIPANTS, MINUTES, 600, 3)
    for token in range(MINUTES // MINUTES_PER_TOKEN):  # token k is 4**k times as active as token 0
        days[:, token * MINUTES_PER_TOKEN:(token + 1) * MINUTES_PER_TOKEN] *= 4**token
    masking_loss = {}
    for weighted in (False, True):
        torch.manual_seed(0)  # the same stub outputs, masks and negatives
        module = make_module(0, 0, activity_weighted=weighted)
        module._trainer = SimpleNamespace(world_size=1)
        module.log_dict = lambda metrics, **_: masking_loss.__setitem__(weighted, metrics['train/masking_loss'])
        module.training_step({'data': days})

    (plain_logits, _, no_weights), (logits, positive, weights) = calls
    assert no_weights is None
    torch.testing.assert_close(logits, plain_logits, rtol=0, atol=0)  # only the loss weighting differs
    per_day = weights.reshape(2 * PARTICIPANTS, -1)  # masked tokens 0-5 of each day
    torch.testing.assert_close(per_day.mean(dim=1), torch.ones(len(per_day)))
    assert (per_day.diff(dim=1) > 0).all()  # more active tokens weigh more
    token_losses = F.cross_entropy(logits, positive, reduction='none')
    torch.testing.assert_close(masking_loss[True], (token_losses * weights).mean())


@pytest.mark.parametrize(('contrastive_weight', 'local_weight'), WEIGHTS)
def test_epoch_summary_lists_only_weighted_losses(caplog, contrastive_weight, local_weight):
    module = make_module(contrastive_weight, local_weight)
    names = ['total_loss', 'masking_loss', 'masking_accuracy']
    names += ['contrastive_loss', 'contrastive_top1'] * (contrastive_weight > 0)
    names += ['local_loss', 'local_top1'] * (local_weight > 0)
    names += ['grad_norm', 'grad_norm_cnn', 'grad_norm_transformer']
    # Only metrics that were logged exist, so asking for any other one would raise a KeyError.
    module._trainer = SimpleNamespace(
        is_global_zero=True, current_epoch=0, global_step=7,
        callback_metrics={f'train/{name}_epoch': torch.tensor(0.5) for name in names},
    )

    with caplog.at_level(logging.INFO, logger='sensori.lightning_modules'):
        module.on_train_epoch_end()

    assert 'Epoch 1 complete; step=7; ' + ' '.join(f'{name}=0.5000' for name in names) in caplog.text


class PairModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.masked_projection = torch.nn.Identity()
        self.contrastive_projection = torch.nn.Identity()
        self.local_projection = torch.nn.Identity()

    def forward(self, days):
        tokens = days.mean(2)
        return tokens, tokens, torch.tensor([[0, 2]], device=days.device).expand(len(days), -1)


def test_distributed_day_gather_keeps_positive_pairs(monkeypatch):
    cfg = OmegaConf.create(dict(minutes_per_token=1, activity_weighted_masked_loss=False,
                                n_negatives=2, masked_logit_temp=0.1, contrastive_weight=0.1,
                                contrastive_logit_temp=0.1, local_weight=0, local_logit_temp=0.1))
    module = SensoriModule(cfg, model=PairModel())
    module._trainer = SimpleNamespace(world_size=2)
    # Each rank has two participants, with paired days adjacent.
    rank0 = torch.eye(4)[:2].repeat_interleave(2, dim=0)
    rank1 = torch.eye(4)[2:].repeat_interleave(2, dim=0)
    gathered = torch.stack((rank0, rank1))
    monkeypatch.setattr(module, 'all_gather', lambda *args, **kwargs: gathered)
    monkeypatch.setattr(module, 'log_dict', lambda *args, **kwargs: None)
    seen = []

    def check_pairs(embeddings, temperature):
        logits, positive = pair_contrastive_logits(embeddings, temperature)
        assert torch.equal(embeddings, torch.eye(4).repeat_interleave(2, dim=0))
        assert torch.equal(logits.argmax(1), positive)
        seen.append(True)
        return logits, positive

    monkeypatch.setattr(lightning_modules, 'pair_contrastive_logits', check_pairs)
    loss = module.training_step({'data': torch.randn(4, 4, 6, 4)})
    assert seen == [True] and torch.isfinite(loss)


def norm(parameters):
    return torch.linalg.vector_norm(torch.cat([p.grad.flatten() for p in parameters if p.grad is not None]))


@pytest.mark.parametrize('max_grad_norm', [1.0, 5.0])
def test_norms_are_logged_before_clipping_to_max_grad_norm(max_grad_norm):
    cfg = OmegaConf.create(dict(minutes_per_token=5, conv_layer_config=CONV, conv_bias=False, encoder_dim=16,
                                encoder_attention_heads=2, encoder_ffn_dim=32, dropout=0.0, encoder_layers=1,
                                model_compile=False, contrastive_weight=0.1, local_weight=0,
                                max_grad_norm=max_grad_norm))
    module = SensoriModule(cfg)
    module._trainer = SimpleNamespace(is_global_zero=False)
    module.configure_model()
    for parameter in module.model.parameters():
        if parameter.requires_grad:
            parameter.grad = 10 * torch.randn_like(parameter)  # total norm well above max_grad_norm
    cnn = list(module.model.feat_encoder.parameters())
    expected = {'train/grad_norm_cnn': norm(cnn),
                'train/grad_norm_transformer': norm(module.model.encoder.parameters()),
                'train/grad_norm': norm(module.model.parameters())}
    ratio = norm(cnn) / norm(module.model.encoder.parameters())
    logged = {}
    module.log = lambda name, value, **_: logged.__setitem__(name, value)

    module.on_before_optimizer_step(None)

    assert logged.keys() == expected.keys()
    for name, value in expected.items():
        torch.testing.assert_close(logged[name], value)
    torch.testing.assert_close(norm(module.model.parameters()), torch.tensor(max_grad_norm))  # clipped afterwards
    torch.testing.assert_close(norm(cnn) / norm(module.model.encoder.parameters()), ratio)  # one shared factor


class SyntheticDays(Dataset):
    """Days (participant, day) whose 'embedding' encodes the key, so the export order can be checked."""

    participant_ids = ('p0', 'p1', 'p2')

    def __init__(self, keys, cohort):
        self.keys, self.cohort = keys, cohort
        self.samples = [(participant, day, None) for participant, day in sorted(keys)]  # as DayDataset orders them

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        participant, day = self.keys[index]
        return {'data': torch.tensor([participant, day, self.cohort], dtype=torch.float32),
                'participant_index': participant, 'day_id': day}


class IdentityModel(torch.nn.Module):
    cfg = OmegaConf.create({'model_compile': False})

    def __init__(self):
        super().__init__()
        self.contrastive_projection = torch.nn.Linear(1, 1)
        self.local_projection = torch.nn.Linear(1, 1)

    def forward(self, data, output):
        assert output in ('embedding', 'pre_token')
        return data if output == 'embedding' else data.unsqueeze(1)  # one token per day


def trainer(root):
    return L.Trainer(default_root_dir=root, accelerator='cpu', devices=1, logger=False, enable_checkpointing=False,
                     enable_progress_bar=False, enable_model_summary=False)


def config(*overrides):
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        return compose(config_name='config', overrides=list(overrides))


@pytest.mark.parametrize('mode, folder', [('inference', 'embeddings'), ('pretraining', 'embeddings/epoch_0')])
def test_each_cohort_is_saved_under_its_name_with_days_grouped_by_participant(tmp_path, mode, folder):
    keys = [(2, 1), (0, 0), (2, 0), (0, 3), (1, 0)]  # unsorted, as a sampler may deliver them
    cfg = config(f'mode={mode}', '~test_data.datasets', '+test_data.datasets={first: unused, second: unused}')
    loaders = [DataLoader(SyntheticDays(keys, cohort), batch_size=2) for cohort in (0, 1)]
    trainer(tmp_path).validate(SensoriModule(cfg, model=IdentityModel()), dataloaders=loaders, verbose=False)

    saved = sorted(path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob('*.npy'))
    assert saved == [f'{folder}/first_embs.npy', f'{folder}/second_embs.npy']
    for cohort, name in enumerate(('first', 'second')):
        embeddings = np.load(tmp_path / folder / f'{name}_embs.npy', allow_pickle=True).item()
        assert list(embeddings) == ['p0', 'p1', 'p2']
        for participant, days in enumerate(embeddings.values()):
            expected = [[participant, day, cohort] for p, day in sorted(keys) if p == participant]
            np.testing.assert_array_equal(days, np.array(expected, dtype=np.float32))


def test_a_token_output_is_written_in_dataset_order_with_its_day_index(tmp_path):
    keys = [(2, 1), (0, 0), (2, 0), (0, 3), (1, 0)]  # unsorted, as a sampler may deliver them
    cfg = config('mode=inference', 'test_data.output=pre_token', '~test_data.datasets',
                 '+test_data.datasets={first: unused}')
    loader = DataLoader(SyntheticDays(keys, 0), batch_size=2)
    trainer(tmp_path).validate(SensoriModule(cfg, model=IdentityModel()), dataloaders=[loader], verbose=False)

    values = np.load(tmp_path / 'embeddings/first_pre_token.npy', mmap_mode='r')
    index = (tmp_path / 'embeddings/first_pre_token_days.csv').read_text().split()
    assert values.dtype == np.float16 and values.shape == (5, 1, 3)
    assert index == ['participant,day_id', *(f'p{participant},{day}' for participant, day in sorted(keys))]
    np.testing.assert_array_equal(values[:, 0], np.array([[p, d, 0] for p, d in sorted(keys)], dtype=np.float16))


class RandomDays(Dataset):
    participant_ids = ('p0', 'p1')
    keys = [(0, 0), (0, 1), (1, 0)]
    days = torch.randn(3, 10, 600, 3, generator=torch.Generator().manual_seed(0))

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        participant, day = self.keys[index]
        return {'data': self.days[index], 'participant_index': participant, 'day_id': day}


def test_a_checkpoint_reloads_with_load_sensori_and_reproduces_the_exported_embeddings(tmp_path):
    conv = ','.join(f'[{",".join(map(str, layer))}]' for layer in CONV)
    cfg = config('mode=pretraining', 'model_compile=false', 'dropout=0.0', 'encoder_dim=16',
                 'encoder_attention_heads=2', 'encoder_ffn_dim=32', 'encoder_layers=1', f'conv_layer_config=[{conv}]',
                 '~test_data.datasets', '+test_data.datasets={first: unused}')
    module, run = SensoriModule(cfg), trainer(tmp_path)
    run.validate(module, dataloaders=[DataLoader(RandomDays(), batch_size=2)], verbose=False)
    run.save_checkpoint(tmp_path / 'sensori.ckpt')

    model = load_sensori(tmp_path / 'sensori.ckpt')
    trained = module.model.state_dict()
    assert model.state_dict().keys() == trained.keys()
    assert all(torch.equal(tensor, trained[name]) for name, tensor in model.state_dict().items())
    exported = np.load(tmp_path / 'embeddings/epoch_0/first_embs.npy', allow_pickle=True).item()
    with torch.inference_mode():
        reloaded = model(RandomDays.days, output='embedding').numpy()
    np.testing.assert_allclose(np.concatenate(list(exported.values())), reloaded, rtol=1e-5, atol=1e-6)

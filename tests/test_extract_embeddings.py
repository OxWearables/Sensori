"""extract_embeddings.py: raw recordings to preprocessed day files and day-level Sensori embeddings."""

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

import extract_embeddings
from preprocessing import prepare_accelerometry
from sensori.model import Sensori

CONV = [[8, 10, 5], [8, 3, 2], [8, 3, 2], [8, 3, 2], [8, 2, 2], [8, 3, 2], [8, 3, 2]]  # one vector per minute
TINY = dict(minutes_per_token=5, conv_layer_config=CONV, conv_bias=False, encoder_dim=16, encoder_attention_heads=2,
            encoder_ffn_dim=32, dropout=0.0, encoder_layers=1)


def tiny_model():
    torch.manual_seed(0)
    return Sensori(OmegaConf.create(TINY)).eval()


def random_days(n, seed=0):
    return np.random.default_rng(seed).normal(0, 0.3, (n, 1440, 600, 3)).astype(np.float32)


def worn(off_minutes=0, samples=0):
    """One day's wear mask: fully worn, except the first off_minutes, which have `samples` worn samples each."""
    wear = np.full(1440, 600, np.uint16)
    wear[:off_minutes] = samples
    return wear


def recording(wears, seed=0):
    """preprocess() output with one complete day per wear mask, between a partial first and last day."""
    n = len(wears)
    return prepare_accelerometry.Preprocessed(
        days=random_days(n, seed),
        wear=np.stack(wears),
        summary=pd.DataFrame({
            'time': pd.date_range('2020-01-01', periods=n + 2),
            'wear_seconds': [3600.0, *(wear.sum() / 10 for wear in wears), 3600.0],
            'output_file': ['', *(f'day_{i}.npy' for i in range(1, n + 1)), ''],
            'wear_file': ['', *(f'wear_{i}.npy' for i in range(1, n + 1)), ''],
        }),
        info={'participant_eligibility': 1},
    )


def failed_recording():
    return prepare_accelerometry.Preprocessed(
        days=np.empty((0, 1440, 600, 3), np.float32), wear=np.empty((0, 1440), np.uint16),
        summary=pd.DataFrame({'time': pd.date_range('2020-01-01', periods=2), 'wear_seconds': [3600.0, 3600.0],
                              'output_file': ['', ''], 'wear_file': ['', '']}),
        info={'participant_eligibility': 0},
    )


def run(monkeypatch, tmp_path, name, data, model, *args, output=None):
    """main() on a fake recording `name`: preprocessing returns (or raises) data and the model is `model`."""

    def preprocess(path, *rest):
        if isinstance(data, Exception):
            raise data
        return data

    monkeypatch.setattr(prepare_accelerometry, 'preprocess', preprocess)
    monkeypatch.setattr(extract_embeddings, 'load_sensori',
                        lambda checkpoint, device: model if device == 'cpu' else pytest.fail(device))
    return extract_embeddings.main(['-f', str(tmp_path / name), '-o', output or str(tmp_path / 'out'),
                                    '--checkpoint', 'sensori_pretrained.pt', *args])


def test_a_period_is_worn_only_when_all_five_minutes_have_at_least_540_worn_samples():
    wear = worn()[None].copy()
    wear[0, 5] = 539  # period 1: one minute below 90% of 600 samples
    wear[0, 10] = 540  # period 2: exactly 90%, still worn
    periods = extract_embeddings.worn_periods(wear)
    assert periods.shape == (1, 288) and periods[0, :3].tolist() == [True, False, True] and periods[0, 3:].all()


@pytest.mark.parametrize('wear', [
    np.full(1440, 600, np.uint16),  # no day axis
    np.full((1, 1439), 600, np.uint16),  # not 1440 minutes
    np.full((1, 1440), 600.0),  # not a count
    np.full((1, 1440), 601, np.uint16),  # more than 600 samples in a minute
    np.full((1, 1440), -1, np.int16),  # negative
])
def test_a_wear_mask_with_the_wrong_shape_type_or_values_is_rejected(wear):
    with pytest.raises(ValueError, match='wear'):
        extract_embeddings.worn_periods(wear)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def test_a_fully_worn_day_gets_the_models_own_day_embedding_and_a_partly_worn_day_only_its_worn_periods():
    model, days = tiny_model(), random_days(3)
    wear = np.stack([worn(), worn(), worn()])
    wear[0, 100:400] = 0  # periods 20-79 not worn
    wear[2, 1000:] = 300  # periods 200-287 not worn
    kept = torch.ones((3, 288), dtype=torch.bool)
    kept[0, 20:80] = kept[2, 200:] = False
    with torch.no_grad():
        own = model(torch.from_numpy(days), output='embedding').numpy()
        tokens = model(torch.from_numpy(days), output='pre_token')
        positions = model.encoder.positional_encoding[:288, 0]
        worn_only = [model.encoder.layer_norm(model.encoder.layers((tokens[d, kept[d]] + positions[kept[d]])[None]))[0]
                     .mean(0).numpy() for d in (0, 2)]

    embeddings = extract_embeddings.embed_days(model, days, wear)

    # unit length, as the paper's fine-tuned embeddings
    np.testing.assert_allclose(np.linalg.norm(embeddings, axis=1), 1, rtol=1e-6)
    np.testing.assert_allclose(embeddings[1], unit(own[1]), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(embeddings[[0, 2]], unit(np.stack(worn_only)), rtol=1e-5, atol=1e-5)


def test_a_partly_worn_day_runs_the_transformer_once(monkeypatch):
    model = tiny_model()
    monkeypatch.setattr(model.encoder, 'forward', lambda *args: pytest.fail('full-day Transformer run'))
    assert extract_embeddings.embed_days(model, random_days(1), worn(60)[None]).shape == (1, 16)


def test_no_days_give_no_embeddings():
    no_wear = np.empty((0, 1440), np.uint16)
    assert extract_embeddings.worn_periods(no_wear).shape == (0, 288)
    assert extract_embeddings.embed_days(tiny_model(), random_days(0), no_wear).shape == (0, 16)


def test_a_day_without_a_worn_period_cannot_be_embedded():
    with pytest.raises(ValueError, match='worn'):
        extract_embeddings.embed_days(tiny_model(), random_days(1), worn(1440)[None])


def test_the_recording_gets_the_files_of_prepare_accelerometry_and_the_embeddings_of_days_worn_22_hours(
        tmp_path, monkeypatch):
    model, data = tiny_model(), recording([worn(), worn(360)], seed=1)

    assert run(monkeypatch, tmp_path, 'a.cwa', data, model) == 0

    assert sorted(p.name for p in (tmp_path / 'out' / 'a').iterdir()) == [
        'day_1.npy', 'day_2.npy', 'day_embeddings.csv', 'info.json', 'wear_1.npy', 'wear_2.npy', 'wear_duration.csv']
    table = pd.read_csv(tmp_path / 'out' / 'a' / 'day_embeddings.csv')
    assert table.columns.tolist() == ['day_file', 'date', 'wear_hours', *(f'emb_{i:03d}' for i in range(16))]
    assert table[['day_file', 'date', 'wear_hours']].values.tolist() == [['day_1.npy', '2020-01-02', 24.0]]
    expected = extract_embeddings.embed_days(model, data.days[:1], data.wear[:1])[0]
    np.testing.assert_allclose(table.filter(like='emb_').to_numpy(float)[0], expected, rtol=1e-6)


def test_the_folder_is_named_after_the_file_without_its_extension(tmp_path, monkeypatch):
    assert run(monkeypatch, tmp_path, 'b.csv.gz', recording([worn()]), tiny_model()) == 0
    assert (tmp_path / 'out' / 'b' / 'day_embeddings.csv').exists()


def test_an_output_folder_under_the_home_directory_can_be_given_with_a_tilde(tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    assert run(monkeypatch, tmp_path, 'a.cwa', recording([worn()]), tiny_model(), output='~/out') == 0
    assert (tmp_path / 'out' / 'a' / 'day_embeddings.csv').exists()


@pytest.mark.parametrize('hours', ['-1', '24.5', 'nan', 'inf'])
def test_min_wear_hours_outside_0_to_24_is_refused_before_any_work(tmp_path, monkeypatch, hours):
    monkeypatch.setattr(extract_embeddings, 'load_sensori', lambda *args: pytest.fail('model loaded'))
    with pytest.raises(SystemExit):
        extract_embeddings.main(['-f', str(tmp_path / 'a.cwa'), '-o', str(tmp_path / 'out'),
                                 '--checkpoint', 'sensori_pretrained.pt', '--min-wear-hours', hours])


def test_min_wear_hours_0_embeds_partly_worn_days_and_skips_days_without_a_worn_period(tmp_path, monkeypatch, caplog):
    model, data = tiny_model(), recording([worn(360), worn(1440)])

    assert run(monkeypatch, tmp_path, 'a.cwa', data, model, '--min-wear-hours', '0') == 0

    table = pd.read_csv(tmp_path / 'out' / 'a' / 'day_embeddings.csv')
    assert table[['day_file', 'date', 'wear_hours']].values.tolist() == [['day_1.npy', '2020-01-02', 18.0]]
    expected = extract_embeddings.embed_days(model, data.days[:1], data.wear[:1])[0]
    np.testing.assert_allclose(table.filter(like='emb_').to_numpy(float)[0], expected, rtol=1e-6)
    assert 'no worn five-minute period' in caplog.text


def test_a_recording_that_fails_quality_control_exits_3_without_embeddings(tmp_path, monkeypatch):
    assert run(monkeypatch, tmp_path, 'a.cwa', failed_recording(), tiny_model()) == 3
    assert sorted(p.name for p in (tmp_path / 'out' / 'a').iterdir()) == ['info.json', 'wear_duration.csv']


def test_when_no_day_is_worn_22_hours_the_exit_code_is_3(tmp_path, monkeypatch):
    assert run(monkeypatch, tmp_path, 'a.cwa', recording([worn(360)]), tiny_model()) == 3
    assert not (tmp_path / 'out' / 'a' / 'day_embeddings.csv').exists()


def test_preprocessing_errors_are_raised(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match='cannot read'):
        run(monkeypatch, tmp_path, 'a.cwa', ValueError('cannot read'), tiny_model())


def test_a_folder_that_is_not_empty_is_left_alone(tmp_path, monkeypatch):
    folder = tmp_path / 'out' / 'a'
    folder.mkdir(parents=True)
    (folder / 'keep.txt').write_text('keep')

    with pytest.raises(FileExistsError, match='not empty'):
        run(monkeypatch, tmp_path, 'a.cwa', recording([worn()]), tiny_model())

    assert [p.name for p in folder.iterdir()] == ['keep.txt']


def test_the_model_runs_on_the_cpu_even_with_a_gpu(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    # the fake load_sensori in run() fails for any device but the CPU
    assert run(monkeypatch, tmp_path, 'a.cwa', recording([worn()]), tiny_model()) == 0


def test_a_missing_checkpoint_fails_before_preprocessing(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_accelerometry, 'preprocess', lambda *args: pytest.fail('preprocessed'))
    with pytest.raises(FileNotFoundError):
        extract_embeddings.main(['-f', str(tmp_path / 'a.cwa'), '-o', str(tmp_path / 'out'),
                                 '--checkpoint', str(tmp_path / 'missing.pt')])


def test_the_checkpoint_must_be_given(tmp_path):
    with pytest.raises(SystemExit):
        extract_embeddings.main(['-f', str(tmp_path / 'a.cwa'), '-o', str(tmp_path / 'out')])

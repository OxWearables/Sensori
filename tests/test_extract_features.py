"""Checkpoint handling of the HAR embedding extraction."""

import pytest

import sensori.model
from eval_activity_recognition import extract_features


def test_sensori_without_a_checkpoint_loads_the_default_pretrained_weights(tmp_path, monkeypatch):
    loaded = []
    monkeypatch.setattr(sensori.model, 'load_sensori', lambda checkpoint, device: loaded.append(checkpoint) or 'model')
    monkeypatch.setattr(extract_features, 'extract_sensori', lambda *args: None)

    paths = extract_features.extract_embeddings('sensori', {'PAMAP2': tmp_path}, tmp_path / 'out', device='cpu')

    assert loaded == [None]  # load_sensori(None) downloads sensori_pretrained.pt from Hugging Face
    assert paths == {'PAMAP2': tmp_path / 'out' / 'sensori' / 'PAMAP2.npy'}


@pytest.mark.parametrize('method', ['unimts', 'normwear'])
def test_methods_without_default_weights_still_need_a_checkpoint(tmp_path, method):
    with pytest.raises(ValueError, match='needs --checkpoint'):
        extract_features.extract_embeddings(method, {'PAMAP2': tmp_path}, tmp_path / 'out', device='cpu')

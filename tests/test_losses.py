"""Losses: InfoNCE, day pairs from collation to logits, and local contrast against a brute-force reference."""

import pytest
import torch
import torch.nn.functional as F

from sensori import datasets
from sensori.datasets import DayPairDataset
from sensori.losses import info_nce, local_logits, pair_contrastive_logits


def test_info_nce_returns_loss_and_top1_counting_ties_as_correct():
    logits = torch.tensor([[2.0, 1.0, 0.0], [1.0, 1.0, float('-inf')], [0.0, 3.0, 1.0]])

    loss, top1 = info_nce(logits, torch.zeros(3, dtype=torch.long))

    torch.testing.assert_close(loss, torch.nn.functional.cross_entropy(logits, torch.zeros(3, dtype=torch.long)))
    assert top1.item() == pytest.approx(2 / 3)  # correct, tie (correct), wrong


def test_collation_and_day_loss_agree_on_participants(monkeypatch):
    # Participants deliberately have unrelated IDs; pairing depends on the batch, not ID arithmetic.
    pairs = [[(person, day) for day in (3, 7)] for person in (91, 15, 42)]
    monkeypatch.setattr(datasets, 'collate_day_samples', lambda samples: samples)
    rows = DayPairDataset.collate(pairs)
    assert rows == [(91, 3), (91, 7), (15, 3), (15, 7), (42, 3), (42, 7)]
    embeddings = torch.eye(3).repeat_interleave(2, dim=0).requires_grad_()
    logits, positive = pair_contrastive_logits(embeddings, 0.1)
    assert [rows[i][0] for i in positive] == [row[0] for row in rows]
    assert torch.equal(logits.argmax(1), positive)
    loss, top1 = info_nce(logits, positive)
    loss.backward()
    assert top1 == 1
    assert torch.isfinite(embeddings.grad).all()


@pytest.mark.parametrize('min_negatives', [0, 2, 5])
def test_local_pairing_matches_brute_force(min_negatives):
    generator = torch.Generator().manual_seed(123)
    tokens = torch.randn(12, 7, 8, generator=generator, requires_grad=True)
    activity = torch.exp(torch.empty(12, 7).uniform_(-6, -2, generator=generator))
    # Guarantee some valid matches while retaining missing positives and variable negative counts.
    activity[:, 0] = 0.025
    eligible = activity > 0.005
    expected_losses, expected_people = [], []
    unit = F.normalize(tokens.double(), dim=-1)
    for day in range(12):
        other_days = range(1 - day % 2, 12, 2)
        for token in range(7):
            if not eligible[day, token]:
                continue
            candidates = {}
            for other in other_days:
                options = [(abs(float(activity[day, token].log() - activity[other, t].log())), t)
                           for t in range(7) if eligible[other, t]]
                if options:
                    gap, closest = min(options)
                    if gap <= 0.1:
                        candidates[other // 2] = unit[day, token] @ unit[other, closest] / 0.1
            if day // 2 not in candidates or len(candidates) - 1 < min_negatives:
                continue
            expected_losses.append(torch.logsumexp(torch.stack(list(candidates.values())), 0)
                                   - candidates[day // 2])
            expected_people.append(day // 2)
    logits, positive, kept = local_logits(tokens, activity, 0.1, min_negatives=min_negatives)
    assert positive.tolist() == expected_people
    torch.testing.assert_close(kept, torch.tensor(len(expected_losses) / int(eligible.sum())))
    loss = F.cross_entropy(logits, positive)
    reference = torch.stack(expected_losses).mean()
    torch.testing.assert_close(loss.double(), reference, rtol=1e-5, atol=1e-6)
    actual_grad, = torch.autograd.grad(loss, tokens, retain_graph=True)
    expected_grad, = torch.autograd.grad(reference, tokens)
    torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-4, atol=1e-6)


def test_local_no_eligible_anchors():
    logits, positive, kept = local_logits(torch.ones(12, 3, 4), torch.zeros(12, 3), 0.1)
    assert logits.shape == (0, 6) and positive.numel() == 0
    assert kept == 0

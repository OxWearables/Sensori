import torch
import torch.nn.functional as F


def info_nce(logits, positive, weight=None):
    """InfoNCE shared by the masked, day-level and local losses.

    logits: (N, C) candidate scores with the temperature applied; -inf excludes a candidate.
    positive: (N,) index of each row's positive. weight: optional (N,) per-row loss weights.
    Returns the mean loss and top-1 accuracy; a positive tied with the best candidate counts as correct.
    """
    if weight is None:
        loss = F.cross_entropy(logits, positive)
    else:
        loss = (F.cross_entropy(logits, positive, reduction='none') * weight).mean()

    with torch.no_grad():  # correct when no candidate scores above the positive
        top1 = (logits > logits.gather(1, positive.unsqueeze(1))).any(dim=1).logical_not().float().mean()
    return loss, top1


def pair_contrastive_logits(days, temperature):
    """Day-level logits for (2N, D) day embeddings, rows 2i and 2i + 1 a pair: each day against every other day.

    A day's positive (its pair) is its neighbour, row i ^ 1.
    Cosine similarities are computed in FP32 even under autocast.
    """
    with torch.autocast(device_type=days.device.type, enabled=False):
        days = F.normalize(days.float(), dim=-1, eps=1e-8)
        logits = days @ days.T / temperature
        logits.fill_diagonal_(float('-inf'))
    positive = torch.arange(len(days), device=days.device) ^ 1
    return logits, positive


def masked_logits(predictions, targets, n_negatives, temperature):
    """Logits for (days, masked tokens, D) predictions against their unmasked targets and sampled negatives.

    Candidate 0 is the matching target. Negatives are sampled with replacement from other masked positions
    in the same day. Returns FP32 logits (days * masked tokens, 1 + n_negatives) and zero positive indices.
    """
    batch_size, masked_count, _ = targets.shape
    device = targets.device
    negatives = torch.randint(masked_count - 1, (batch_size, masked_count, n_negatives), device=device)
    negatives = negatives + (negatives >= torch.arange(masked_count, device=device).view(1, -1, 1))  # skip itself

    with torch.autocast(device_type=device.type, enabled=False):
        predictions = F.normalize(predictions.float(), dim=-1, eps=1e-8)
        targets = F.normalize(targets.float(), dim=-1, eps=1e-8)
        similarities = torch.bmm(predictions, targets.transpose(1, 2))
        positives = torch.arange(masked_count, device=device).view(1, -1, 1).expand(batch_size, -1, -1)
        logits = similarities.gather(2, torch.cat((positives, negatives), dim=-1))
    logits = (logits / temperature).flatten(0, 1)
    return logits, torch.zeros(len(logits), dtype=torch.long, device=device)


def local_logits(tokens, activity, temperature, floor=0.005, tolerance=0.1, min_negatives=5):
    """Intensity-matched logits for tokens (2P, T, D), with adjacent days paired per person.

    activity is (2P, T) in g. Match tokens above floor by closest log activity in each other-view day.
    Keep anchors with a same-person positive and at least min_negatives negatives within the log-gap tolerance.
    Return FP32 logits, positive indices and the fraction of eligible anchors kept.
    """
    days, token_count, _ = tokens.shape
    device = tokens.device
    with torch.autocast(device_type=device.type, enabled=False):
        embeddings = F.normalize(tokens.float(), dim=-1, eps=1e-8).flatten(0, 1)
        eligible = activity > floor
        level = activity.float().clamp_min(1e-12).log()
        gaps = torch.empty(days, token_count, days // 2, device=device)
        candidates = torch.empty(days, token_count, days // 2, dtype=torch.long, device=device)
        for view in (0, 1):
            other_days = torch.arange(1 - view, days, 2, device=device)  # each participant's day in the other view
            other_level = level[other_days].masked_fill(~eligible[other_days], float('inf'))
            # For every anchor of this view, the closest-intensity token of each other-view day.
            gap, position = (level[view::2, :, None, None] - other_level).abs_().min(dim=-1)
            gaps[view::2], candidates[view::2] = gap, other_days * token_count + position
        gaps, candidates = gaps.flatten(0, 1), candidates.flatten(0, 1)

        person = torch.arange(days, device=device).div(2, rounding_mode='floor').repeat_interleave(token_count)
        matched = gaps <= tolerance
        positive_ok = matched.gather(1, person[:, None]).squeeze(1)
        valid = eligible.flatten() & positive_ok & (matched.sum(dim=1) - 1 >= min_negatives)
        anchors = valid.nonzero().squeeze(1)
        logits = torch.einsum('nd,npd->np', embeddings[anchors], embeddings[candidates[anchors]])
        logits = logits.masked_fill(~matched[anchors], float('-inf')) / temperature
    return logits, person[anchors], valid.sum() / eligible.sum().clamp_min(1)

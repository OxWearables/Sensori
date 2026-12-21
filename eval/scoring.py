"""Point metrics and paired bootstrap distributions for all probe types.

The bootstrap kernels are written in Torch and run on GPU or CPU: every resample is scored from its sample
multiplicities, which reproduces SciPy's paired percentile bootstrap of the sklearn metrics for the same seed.
Estimator construction and fitting live in ``estimators``.
"""

from collections.abc import Iterator
from functools import partial

import numpy as np
import torch
from sklearn import metrics


def _rows_to_dicts(values: np.ndarray, names: tuple[str, ...]) -> list[dict[str, float]]:
    return [{metric: float(value) for metric, value in zip(names, row, strict=True)} for row in values]


def iter_bootstrap_count_batches(
    *, n_samples: int, n_bootstrap: int, batch_size: int, seed: int, device: str | torch.device,
) -> Iterator[torch.Tensor]:
    """Yield batches of bootstrap sample multiplicities.

    NumPy sampling matches SciPy for the same seed; batching bounds peak memory.
    """
    generator = np.random.default_rng(seed)
    for start in range(0, n_bootstrap, batch_size):
        rows = min(batch_size, n_bootstrap - start)
        draws = generator.integers(0, n_samples, size=(rows, n_samples))
        indices = torch.as_tensor(draws, device=device, dtype=torch.long)
        counts = torch.zeros((rows, n_samples), dtype=torch.float64, device=device)
        counts.scatter_add_(1, indices, torch.ones_like(indices, dtype=torch.float64))
        yield counts


def _validate_binary_arrays(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalize and validate the inputs shared by both bootstrap backends."""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    y_score = np.asarray(y_score).ravel()

    if y_pred.shape != y_true.shape or y_score.shape != y_true.shape:
        raise ValueError('Binary targets, predictions, and scores must have the same shape.')
    if not np.isfinite(y_score).all():
        raise ValueError('Binary prediction scores must be finite.')
    for values, name in ((y_true, 'y_true'), (y_pred, 'y_pred')):
        if not np.isin(values, (0, 1)).all():
            raise ValueError(f'{name} must contain only binary labels encoded as 0 and 1.')

    return (
        y_true.astype(np.int64, copy=False),
        y_pred.astype(np.int64, copy=False),
        y_score.astype(float, copy=False),
    )


def _validate_regression_arrays(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Normalize and validate one aligned regression target/prediction pair."""
    y_true = np.asarray(y_true).ravel().astype(float, copy=False)
    y_pred = np.asarray(y_pred).ravel().astype(float, copy=False)

    if y_pred.shape != y_true.shape:
        raise ValueError('Regression targets and predictions must have the same shape.')
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError('Regression targets and predictions must be finite.')
    return y_true, y_pred, y_score


def _validate_prediction_sets(
    y_true: np.ndarray,
    prediction_sets: dict[str, tuple[np.ndarray, np.ndarray | None]],
    validator,
) -> tuple[np.ndarray, dict[str, tuple[np.ndarray, ...]]]:
    """Apply one task validator to every keyed prediction tuple."""
    validated_sets = {}
    for name, prediction_args in prediction_sets.items():
        validated = validator(y_true, *prediction_args)
        y_true, validated_sets[name] = validated[0], tuple(validated[1:])
    return y_true, validated_sets


def _validate_cox_arrays(
    survival_test: np.ndarray,
    prediction_sets: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Normalize and validate aligned Cox targets (a structured event/time array) and risk predictions."""
    survival_test = np.asarray(survival_test).ravel()
    event_name, time_name = survival_test.dtype.names
    event = np.asarray(survival_test[event_name], dtype=bool).copy()
    time_values = np.asarray(survival_test[time_name], dtype=np.float64).copy()
    risks = {name: np.asarray(risk, dtype=np.float64).ravel() for name, risk in prediction_sets.items()}
    if any(len(risk) != len(survival_test) for risk in risks.values()):
        raise ValueError('Cox predictions and test targets have inconsistent lengths.')
    return survival_test, event, time_values, risks


def _binary_metrics_from_counts(
    counts: torch.Tensor,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
) -> torch.Tensor:
    """Calculate sklearn-equivalent binary metrics for each multiplicity row."""
    device = counts.device
    y_true_t = torch.as_tensor(y_true, dtype=torch.long, device=device)
    y_pred_t = torch.as_tensor(y_pred, dtype=torch.long, device=device)
    y_score_t = torch.as_tensor(y_score, dtype=torch.float64, device=device)
    n_samples = len(y_true_t)

    confusion_indicators = torch.stack((
        (y_true_t == 0) & (y_pred_t == 0),
        (y_true_t == 0) & (y_pred_t == 1),
        (y_true_t == 1) & (y_pred_t == 0),
        (y_true_t == 1) & (y_pred_t == 1),
    ), dim=1).to(torch.float64)

    tn, fp, fn, tp = (counts @ confusion_indicators).unbind(dim=1)
    negative = tn + fp
    positive = tp + fn

    # Missing labels contribute zero recall; average only over labels drawn.
    recall_negative = tn / negative.clamp_min(1)
    recall_positive = tp / positive.clamp_min(1)
    observed_class_count = (negative > 0).to(counts.dtype) + (positive > 0).to(counts.dtype)
    accuracy = (recall_negative + recall_positive) / observed_class_count

    f1_negative_denominator = 2 * tn + fp + fn
    f1_positive_denominator = 2 * tp + fp + fn
    f1_label_count = (f1_negative_denominator > 0).to(counts.dtype) + (f1_positive_denominator > 0).to(counts.dtype)
    f1 = (
        2 * tn / f1_negative_denominator.clamp_min(1) + 2 * tp / f1_positive_denominator.clamp_min(1)
    ) / f1_label_count

    # Score order is fixed across bootstrap replicates.
    score_order = torch.argsort(y_score_t, stable=True)
    sorted_scores = y_score_t[score_order]
    sorted_targets = y_true_t[score_order].to(torch.float64)

    # Collapse equal scores so arbitrary within-tie order cannot affect rank metrics.
    group_start = torch.ones(n_samples, dtype=torch.bool, device=device)
    group_start[1:] = sorted_scores[1:] != sorted_scores[:-1]
    score_group = torch.cumsum(group_start.to(torch.long), dim=0) - 1
    n_score_groups = int(score_group[-1].item()) + 1
    if n_score_groups == n_samples:
        score_group = None  # every score distinct: each sample is already its own block

    # Aggregate positive and negative multiplicities within each score.
    sorted_counts = counts[:, score_order]
    positive_weight = sorted_counts * sorted_targets
    negative_weight = sorted_counts * (1 - sorted_targets)

    if score_group is not None:
        grouped_positive = torch.zeros((len(counts), n_score_groups), dtype=counts.dtype, device=counts.device)
        grouped_negative = torch.zeros_like(grouped_positive)
        grouped_positive.index_add_(1, score_group, positive_weight)
        grouped_negative.index_add_(1, score_group, negative_weight)
        positive_weight = grouped_positive
        negative_weight = grouped_negative

    # Positives beat lower-score negatives; score ties receive half credit.
    negatives_below = torch.cumsum(negative_weight, dim=1) - negative_weight
    concordant = (positive_weight * (negatives_below + 0.5 * negative_weight)).sum(dim=1)
    auroc = concordant / (positive * negative).clamp_min(1)

    # Average precision sweeps thresholds from the highest score down, hence flip(1).
    descending_positive = positive_weight.flip(1)
    descending_total = (positive_weight + negative_weight).flip(1)
    cumulative_positive = torch.cumsum(descending_positive, dim=1)
    cumulative_total = torch.cumsum(descending_total, dim=1)
    precision_sum = (descending_positive * cumulative_positive / cumulative_total.clamp_min(1)).sum(dim=1)
    auprc = precision_sum / positive.clamp_min(1)

    valid_rank_metrics = (negative > 0) & (positive > 0)
    auroc = torch.where(valid_rank_metrics, auroc, torch.nan)
    auprc = torch.where(valid_rank_metrics, auprc, torch.nan)
    return torch.stack((accuracy, f1, auroc, auprc), dim=1)


def _regression_metrics_from_counts(
    counts: torch.Tensor,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None = None,
) -> torch.Tensor:
    """Calculate weighted regression metrics without materializing resampled values."""
    y_true_t = torch.as_tensor(y_true, dtype=torch.float64, device=counts.device)
    y_pred_t = torch.as_tensor(y_pred, dtype=torch.float64, device=counts.device)
    n_samples = y_true_t.numel()
    residuals = y_true_t - y_pred_t
    mae = counts @ residuals.abs() / n_samples
    residual_square_sum = counts @ residuals.square()

    drawn = counts > 0

    def is_constant(values: torch.Tensor) -> torch.Tensor:
        return torch.where(drawn, values, -torch.inf).amax(dim=1) == torch.where(drawn, values, torch.inf).amin(dim=1)

    true_constant = is_constant(y_true_t)
    pred_constant = is_constant(y_pred_t)

    # Center first to avoid cancellation in the closed-form sums.
    y_true_t = y_true_t - y_true_t.mean()
    y_pred_t = y_pred_t - y_pred_t.mean()
    true_sum = counts @ y_true_t
    pred_sum = counts @ y_pred_t
    cross_sum = counts @ (y_true_t * y_pred_t)
    true_centered_sum = (counts @ y_true_t.square() - true_sum.square() / n_samples).clamp_min(0)
    pred_centered_sum = (counts @ y_pred_t.square() - pred_sum.square() / n_samples).clamp_min(0)

    raw_r2 = 1 - residual_square_sum / true_centered_sum
    r2 = torch.where(
        ~true_constant,
        raw_r2,
        torch.where(residual_square_sum == 0, torch.ones_like(raw_r2), torch.zeros_like(raw_r2)),
    )

    pearson = (cross_sum - true_sum * pred_sum / n_samples) / torch.sqrt(true_centered_sum * pred_centered_sum)
    pearson = torch.where(
        true_constant | pred_constant,
        torch.full_like(pearson, torch.nan),
        pearson,
    )
    return torch.stack((mae, r2, pearson), dim=1)


@torch.inference_mode()
def _bootstrap_metrics_from_counts(
    y_true: np.ndarray,
    prediction_sets: dict[str, tuple[np.ndarray, np.ndarray | None]],
    validator,
    metric_fn,
    metric_names: tuple[str, ...],
    *,
    n_bootstrap: int,
    seed: int,
    batch_size: int,
    device: str | torch.device,
) -> dict[str, list[dict[str, float]]]:
    y_true, prediction_sets = _validate_prediction_sets(y_true, prediction_sets, validator)
    distributions: dict[str, list[torch.Tensor]] = {name: [] for name in prediction_sets}
    for counts in iter_bootstrap_count_batches(
        n_samples=len(y_true), n_bootstrap=n_bootstrap, batch_size=batch_size, seed=seed, device=device,
    ):
        for name, prediction_args in prediction_sets.items():
            distributions[name].append(metric_fn(counts, y_true, *prediction_args).cpu())

    return {name: _rows_to_dicts(torch.cat(batches).numpy(), metric_names) for name, batches in distributions.items()}


def _uno_c_from_counts(
    bootstrap_counts: torch.Tensor,
    event: torch.Tensor,
    time_values: torch.Tensor,
    risk: torch.Tensor,
    ipcw_squared: torch.Tensor,
    *,
    batch_size: int,
    tied_tol: float = 1e-8,
) -> torch.Tensor:
    """Evaluate exact batched Uno C-indices from bootstrap multiplicities."""
    n_bootstrap = len(bootstrap_counts)
    source_indices = torch.nonzero(event & (ipcw_squared != 0), as_tuple=False).flatten()
    numerator = torch.zeros(n_bootstrap, dtype=torch.float64, device=bootstrap_counts.device)
    denominator = torch.zeros_like(numerator)
    candidate_time = time_values.unsqueeze(0)
    candidate_event = event.unsqueeze(0)
    candidate_risk = risk.unsqueeze(0)

    for source_start in range(0, len(source_indices), batch_size):
        source_idx = source_indices[source_start : source_start + batch_size]
        source_time = time_values[source_idx].unsqueeze(1)
        source_risk = risk[source_idx].unsqueeze(1)
        comparable = (candidate_time > source_time) | ((candidate_time == source_time) & ~candidate_event)
        tied_risk = torch.abs(candidate_risk - source_risk) <= tied_tol
        concordant = (candidate_risk < source_risk) & ~tied_risk
        score = concordant.to(torch.float64) + 0.5 * tied_risk.to(torch.float64)

        coefficients = torch.cat((score * comparable, comparable.to(torch.float64)), dim=0).transpose(0, 1).contiguous()
        pair_sums = bootstrap_counts @ coefficients
        source_weight = bootstrap_counts[:, source_idx] * ipcw_squared[source_idx]
        chunk_size = len(source_idx)
        numerator += (source_weight * pair_sums[:, :chunk_size]).sum(dim=1)
        denominator += (source_weight * pair_sums[:, chunk_size:]).sum(dim=1)

    result = numerator / denominator
    return torch.where(denominator > 0, result, torch.full_like(result, torch.nan))


@torch.inference_mode()
def bootstrap_cox_metrics_paired(
    survival_train: np.ndarray,
    survival_test: np.ndarray,
    prediction_sets: dict[str, np.ndarray],
    *,
    tau: float,
    n_bootstrap: int,
    seed: int,
    batch_size: int,
    device: str | torch.device = 'cuda',
) -> dict[str, list[dict[str, float]]]:
    """Bootstrap several Cox models against one shared set of resamples."""
    from sksurv.metrics import CensoringDistributionEstimator

    survival_test, event, time_values, risks = _validate_cox_arrays(survival_test, prediction_sets)
    n_test = len(survival_test)

    try:
        mask = time_values < tau
        ipcw = np.zeros(n_test, dtype=np.float64)
        if np.any(mask):
            censoring = CensoringDistributionEstimator().fit(survival_train)
            ipcw[mask] = censoring.predict_ipcw(survival_test[mask])
        ipcw_squared = np.square(ipcw)
    except Exception:
        return {name: [{'Uno-C': np.nan} for _ in range(n_bootstrap)] for name in risks}

    event_t = torch.as_tensor(event, dtype=torch.bool, device=device)
    time_t = torch.as_tensor(time_values, dtype=torch.float64, device=device)
    risk_tensors = {name: torch.as_tensor(risk, dtype=torch.float64, device=device) for name, risk in risks.items()}
    ipcw_t = torch.as_tensor(ipcw_squared, dtype=torch.float64, device=device)
    distributions: dict[str, list[torch.Tensor]] = {name: [] for name in risks}

    for bootstrap_counts in iter_bootstrap_count_batches(
        n_samples=n_test, n_bootstrap=n_bootstrap, batch_size=batch_size, seed=seed, device=device,
    ):
        for name, risk_t in risk_tensors.items():
            uno_c = _uno_c_from_counts(bootstrap_counts, event_t, time_t, risk_t, ipcw_t, batch_size=batch_size)
            distributions[name].append(uno_c.unsqueeze(1).cpu())

    return {name: _rows_to_dicts(torch.cat(batches).numpy(), ('Uno-C',)) for name, batches in distributions.items()}


# Point metrics.
def _classification_point(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    """Binary metrics on 0/1-encoded labels and the positive-class score; rank metrics need both classes."""
    y_true, y_pred, y_score = _validate_binary_arrays(y_true, y_pred, y_score)
    both_classes = len(np.unique(y_true)) == 2
    return {
        'acc': metrics.balanced_accuracy_score(y_true, y_pred),
        'F1_macro': metrics.f1_score(y_true, y_pred, average='macro'),
        'AUROC': metrics.roc_auc_score(y_true, y_score) if both_classes else np.nan,
        'AUPRC': metrics.average_precision_score(y_true, y_score) if both_classes else np.nan,
    }


def _regression_point(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None = None,
) -> dict[str, float]:
    y_true, y_pred, _ = _validate_regression_arrays(y_true, y_pred, y_score)
    return {
        'MAE': metrics.mean_absolute_error(y_true, y_pred),
        'R2': metrics.r2_score(y_true, y_pred),
        'PearsonR': np.corrcoef(y_true, y_pred)[0, 1],
    }


def _cox_point(
    survival_train: np.ndarray,
    survival_test: np.ndarray,
    risk: np.ndarray,
    *,
    tau: float,
) -> dict[str, float]:
    """Compute Uno's C-index (NaN when IPCW is not estimable) and the calibration slope: the coefficient of an
    unpenalized Cox model with the risk score as its only covariate (NaN when it cannot be fitted, e.g. no event or a
    constant score)."""
    from sksurv.linear_model import CoxPHSurvivalAnalysis
    from sksurv.metrics import concordance_index_ipcw

    survival_test = np.asarray(survival_test).ravel()
    risk = np.asarray(risk, dtype=float).ravel()
    try:
        uno_c = float(concordance_index_ipcw(survival_train, survival_test, risk, tau=tau)[0])
    except Exception:
        uno_c = np.nan
    try:
        calibration = CoxPHSurvivalAnalysis(alpha=0.0)
        calibration.fit(risk.reshape(-1, 1), survival_test)
        calibration_slope = float(calibration.coef_[0])
    except Exception:
        calibration_slope = np.nan
    return {'Uno-C': uno_c, 'Cal-slope': calibration_slope}


# Per probe type: the metric names, the point metrics and the paired bootstrap (keyword ``device``: 'cuda' or 'cpu').
class ClassificationMetrics:
    names = ('acc', 'F1_macro', 'AUROC', 'AUPRC')
    point = staticmethod(_classification_point)
    bootstrap = staticmethod(partial(
        _bootstrap_metrics_from_counts, validator=_validate_binary_arrays, metric_fn=_binary_metrics_from_counts,
        metric_names=names,
    ))


class RegressionMetrics:
    names = ('MAE', 'R2', 'PearsonR')
    point = staticmethod(_regression_point)
    bootstrap = staticmethod(partial(
        _bootstrap_metrics_from_counts, validator=_validate_regression_arrays,
        metric_fn=_regression_metrics_from_counts, metric_names=names,
    ))


class CoxMetrics:
    names = ('Uno-C', 'Cal-slope')
    point = staticmethod(_cox_point)
    bootstrap = staticmethod(bootstrap_cox_metrics_paired)  # Uno-C only

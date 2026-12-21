"""Linear-probe evaluation for tabular health and outcome targets."""

import copy
import os
import re
import time

import hydra
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf, open_dict
from sklearn.model_selection import KFold, StratifiedKFold
from tqdm import tqdm

from eval.cohort import CATEGORICAL_COLUMNS, Cohort, cohort_config, load_cohort
from eval.estimators import ProbeMethod, make_probe


def _score_predictions(
    probe: ProbeMethod,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
    cfg: DictConfig,
    *,
    confidence_intervals: bool,
) -> dict[str, float]:
    """Return point metrics, fitted regularization, and optional bootstrap CIs."""
    result = {name: float(value) for name, value in probe.test(y_true, y_pred, y_proba).items()}
    estimator = getattr(probe.probe_fn, 'estimator_', probe.probe_fn)
    for parameter in ('C', 'alpha'):
        if hasattr(estimator, parameter):
            result[parameter] = float(getattr(estimator, parameter))

    if confidence_intervals and cfg.bootstrap_n > 0:
        distribution = probe.bootstrap(
            y_true, y_pred, y_proba, n_bootstrap=cfg.bootstrap_n, seed=cfg.seed, batch_size=256, backend=cfg.backend,
        )
        for metric in distribution[0]:
            low, high = np.nanpercentile([sample[metric] for sample in distribution], [2.5, 97.5])
            result[f'{metric}_lo'] = float(low)
            result[f'{metric}_hi'] = float(high)
    return result


def safe_filename(text: str) -> str:
    text = re.sub(r'[^A-Za-z0-9._+-]+', '_', str(text)).strip('_')
    return text[:160] if text else 'target'


def build_prediction_frame(
    eids: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
) -> pd.DataFrame:
    """Build one target's participant-level prediction table."""
    if y_true.dtype.names is not None:
        event_name, time_name = y_true.dtype.names
        return pd.DataFrame({
            'eid': eids.astype(str),
            'event': np.asarray(y_true[event_name]).astype(int),
            'time': np.asarray(y_true[time_name]).astype(float),
            'risk': np.asarray(y_pred).ravel(),
        })

    frame = pd.DataFrame({
        'eid': eids.astype(str), 'y_true': np.asarray(y_true).ravel(), 'y_pred': np.asarray(y_pred).ravel(),
    })
    if y_proba is not None:
        frame['y_score'] = np.asarray(y_proba)[:, 1]
    return frame


def save_evaluation_outputs(
    results: dict,
    prediction_tables: dict[str, list[pd.DataFrame]],
    eval_cfg: DictConfig,
    *,
    cohort_name: str | None = None,
) -> None:
    """Save one cohort's metric summary and optional participant predictions."""
    group_name = f'{eval_cfg.fit_set}_to_{cohort_name}' if cohort_name is not None else eval_cfg.fit_set
    file_stem = f'f_{eval_cfg.feature_set}_e_{safe_filename(eval_cfg.eval_task)}'
    if eval_cfg.multi_day_consistency:
        file_stem += f'_days{eval_cfg.test_used_days}'  # a sweep over the day count keeps every result

    results_dir = os.path.join(eval_cfg.output_dir, group_name)
    os.makedirs(results_dir, exist_ok=True)
    output_path = os.path.join(results_dir, f'{file_stem}.csv')

    report_fold_spread = cohort_name is None
    rows = []
    for target, target_result in results.items():
        row = {'task': target, 'N': target_result['N']}
        for metric, value in target_result.items():
            if metric == 'N':
                continue
            if metric in {'C', 'alpha'}:
                parameter_values = value if report_fold_spread else [value]
                row[metric] = (
                    f'{float(parameter_values[0]):g}'
                    if len(set(parameter_values)) == 1
                    else ';'.join(f'{float(item):g}' for item in parameter_values)
                )
            elif report_fold_spread:
                row[f'{metric}_mean'] = np.mean(value)
                row[f'{metric}_std'] = np.std(value)
            else:
                row[metric] = float(value)
        rows.append(row)
    pd.DataFrame(rows).round(6).to_csv(output_path, index=False)
    print(f'Evaluation summary saved to: {output_path}')

    if not eval_cfg.save_individual_predictions or not any(prediction_tables.values()):
        return

    for target, frames in prediction_tables.items():
        if frames:
            name = f'{file_stem}_individual_predictions_{safe_filename(target)}.csv'
            # Ten significant digits, not a number of decimals: the scores of a strongly penalized model can span a
            # few 1e-4, where six decimals leave ties and a metric recomputed from the file differs from the table.
            pd.concat(frames, ignore_index=True).to_csv(os.path.join(results_dir, name), index=False,
                                                        float_format='%.10g')
    print(f'Individual predictions saved next to it: {file_stem}_individual_predictions_<target>.csv')


def impute_and_scale(
    train_X: torch.Tensor,
    test_Xs: dict[str, torch.Tensor],
    columns,
    *,
    normalize: bool,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Fit preprocessing on ``train_X`` and apply it to every test tensor.

    Categorical features use mode imputation and are not scaled. Continuous features use
    median imputation and optional z-score scaling.
    """
    # A feature with no data anywhere in a cohort cannot be fitted on.
    for cohort_name, values in {'the fit set': train_X, **test_Xs}.items():
        absent = values.isnan().all(dim=0)
        if bool(absent.any()):
            names = [column for column, gone in zip(columns, absent.tolist(), strict=True) if gone]
            raise ValueError(f'{cohort_name} has no data for {len(names)} feature column(s): {names}')

    categorical = torch.tensor(
        [column in CATEGORICAL_COLUMNS for column in columns],
        dtype=torch.bool,
        device=train_X.device,
    )
    continuous = ~categorical

    # Only columns that are actually missing something need a fill.
    incomplete = train_X.isnan().any(dim=0)
    for values in test_Xs.values():
        incomplete |= values.isnan().any(dim=0)

    if bool(incomplete.any()):
        # Values always come from the fit set, whichever cohort had the hole.
        fill = torch.zeros(train_X.shape[1], dtype=train_X.dtype, device=train_X.device)
        needs_median, needs_mode = incomplete & continuous, incomplete & categorical
        if bool(needs_median.any()):
            fill[needs_median] = torch.nanquantile(train_X[:, needs_median], 0.5, dim=0)
        if bool(needs_mode.any()):
            # For binary 0/1 columns, the mode is 1 iff the observed mean exceeds 0.5.
            fill[needs_mode] = (torch.nanmean(train_X[:, needs_mode], dim=0) > 0.5).to(fill.dtype)

        train_X = torch.where(train_X.isnan(), fill, train_X)
        test_Xs = {name: torch.where(X.isnan(), fill, X) for name, X in test_Xs.items()}

    if normalize:
        mean = train_X.mean(dim=0, dtype=torch.float64).to(train_X.dtype)
        variance = (train_X - mean).square().mean(dim=0, dtype=torch.float64)
        scale = variance.sqrt().to(train_X.dtype)

        mean = torch.where(continuous, mean, 0)
        scale = torch.where(continuous & (scale != 0), scale, 1)

        train_X = (train_X - mean) / scale
        test_Xs = {name: (X - mean) / scale for name, X in test_Xs.items()}

    return train_X, test_Xs


def evaluate_on_test_sets(train: Cohort, test_sets: dict[str, Cohort], cfg: DictConfig) -> tuple[dict, dict]:
    """Fit each target once and evaluate it on every compatible test set."""
    results = {name: {} for name in test_sets}
    predictions = {name: {} for name in test_sets}
    complete = not cfg.impute_features

    for target_name in tqdm(train.targets, desc='Targets', unit='target', disable=len(train.targets) == 1):
        model_class, train_X, y_train, _ = train.get_data(target_name, require_complete_features=complete)
        probe = make_probe(cfg, model_class)
        reason = probe.unfittable(y_train)
        if reason:
            print(f'  Skipping {target_name}: {reason}.')
            continue

        aligned_tests = {}
        for name, cohort in test_sets.items():
            if target_name not in cohort.targets:
                continue
            _, test_X, y_true, eids = cohort.get_data(target_name, require_complete_features=complete)
            if len(y_true):
                aligned_tests[name] = (test_X, y_true, eids)
            else:
                print(f'  Skipping {name}/{target_name}: no test samples.')
        if not aligned_tests:
            continue

        train_X, processed_tests = impute_and_scale(
            train_X, {name: values[0] for name, values in aligned_tests.items()}, train.columns,
            normalize=cfg.normalize_features,
        )
        probe.fit(train_X, y_train)

        for name, (_, y_true, eids) in aligned_tests.items():
            y_pred, y_proba = probe.predict(processed_tests[name])
            result = _score_predictions(probe, y_true, y_pred, y_proba, cfg, confidence_intervals=True)
            result['N'] = len(y_true)
            results[name][target_name] = result

            if cfg.save_individual_predictions:
                predictions[name].setdefault(target_name, []).append(
                    build_prediction_frame(eids, y_true, y_pred, y_proba)
                )
    return results, predictions


def run_kfold_evaluation(cohort: Cohort, cfg: DictConfig) -> tuple[dict, dict]:
    """Cross-validate every target with fold-local preprocessing."""
    results, predictions = {}, {}

    for target_name in tqdm(cohort.targets, desc=f'Outer CV ({int(cfg.n_fold)} folds/target)', unit='target'):
        model_class, X, y, eids = cohort.get_data(target_name, require_complete_features=not cfg.impute_features)
        if len(y) < cfg.n_fold:
            print(f'  Dropping {target_name}: {len(y)} samples cannot support {cfg.n_fold} folds.')
            continue

        positions = np.arange(len(y))
        # Classification stratifies the folds on its labels, Cox on the event indicator.
        labels = y if model_class == 'classification' else y[y.dtype.names[0]] if model_class == 'cox' else None
        if labels is None:
            splits = KFold(n_splits=cfg.n_fold, shuffle=True, random_state=cfg.seed).split(positions)
        else:
            counts = np.unique(labels, return_counts=True)[1]
            needed = len(counts) == 2 if model_class == 'classification' else bool(labels.any())
            if not needed or counts.min() < cfg.n_fold:
                print(f'  Dropping {target_name}: its classes cannot support {cfg.n_fold} stratified folds.')
                continue
            splits = StratifiedKFold(n_splits=cfg.n_fold, shuffle=True, random_state=cfg.seed).split(positions, labels)

        target_result = {'N': 0}
        for train_rows, validation_rows in splits:
            train_index = torch.as_tensor(train_rows, dtype=torch.long, device=X.device)
            validation_index = torch.as_tensor(validation_rows, dtype=torch.long, device=X.device)
            train_X, validation = impute_and_scale(
                X[train_index], {'validation': X[validation_index]}, cohort.columns, normalize=cfg.normalize_features,
            )
            y_train, y_true = y[train_rows], y[validation_rows]
            probe = make_probe(cfg, model_class).fit(train_X, y_train)

            y_pred, y_proba = probe.predict(validation['validation'])
            fold_result = _score_predictions(probe, y_true, y_pred, y_proba, cfg, confidence_intervals=False)
            target_result['N'] += len(y_true)
            for metric, value in fold_result.items():
                target_result.setdefault(metric, []).append(value)

            if cfg.save_individual_predictions:
                predictions.setdefault(target_name, []).append(
                    build_prediction_frame(eids[validation_rows], y_true, y_pred, y_proba)
                )
        results[target_name] = target_result
    return results, predictions


@hydra.main(version_base=None, config_path='../config', config_name='config_eval')
def runner(cfg: DictConfig) -> None:
    """Load, evaluate, and save one Hydra job."""
    # Kept in cfg for load_cohort; open_dict because Hydra configs are in struct mode.
    with open_dict(cfg):
        cfg.feature_names = str(cfg.feature_set).split('+')

    test_set = [] if cfg.test_set is None else cfg.test_set  # one cohort, a list of cohorts, or null for k-fold
    test_names = [test_set] if isinstance(test_set, str) else list(dict.fromkeys(map(str, test_set)))
    if cfg.multi_day_consistency:
        if 'embedding' not in cfg.feature_names or not test_names:
            raise ValueError('multi_day_consistency requires an embedding feature_set and a held-out test_set.')
        print(
            f'\nTest-time sensitivity: retain test participants with >= {cfg.test_minimum_days} valid days; '
            f'average their first {cfg.test_used_days} day(s).'
        )

    start_time = time.time()
    print('\n' + '=' * 60)
    print('Linear Probe Evaluation')
    print('=' * 60)
    print(f'  Eval task:   {cfg.eval_task}')
    print(f'  Feature set: {cfg.feature_set}')
    if cfg.probe.inner_cv:
        print(f'  Inner CV enabled (folds={cfg.probe.cv_folds})')
    print(f'  {"Test sets" if test_names else "K-folds"}:     {test_names if test_names else cfg.n_fold}')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('\n--- Train ---')
    train = load_cohort(cfg, cohort_config(cfg.data_registry, cfg.fit_set), device=device)
    print(f'  Targets: {len(train.targets)}')

    # A list of test_used_days scores each day count from one fit: the test cohort is loaded once per count.
    day_counts = (list(cfg.test_used_days) if cfg.multi_day_consistency and OmegaConf.is_list(cfg.test_used_days)
                  else [None])
    settings = {}  # test set -> the configuration its results are saved with (its day count)
    if test_names:
        test_sets = {}
        for name in test_names:
            for days in day_counts:
                key, settings_of_key = name, cfg
                if days is not None:
                    key, settings_of_key = (name, days), copy.deepcopy(cfg)
                    with open_dict(settings_of_key):
                        settings_of_key.test_used_days = days
                print(f'\n--- Test: {name}' + ('' if days is None else f', first {days} day(s)') + ' ---')
                test_sets[key] = load_cohort(settings_of_key, cohort_config(cfg.data_registry, name), fit_cohort=train,
                                             device=device)
                settings[key] = settings_of_key
        results, predictions = evaluate_on_test_sets(train, test_sets, cfg)
    else:
        fold_results, fold_predictions = run_kfold_evaluation(train, cfg)
        results, predictions = {None: fold_results}, {None: fold_predictions}

    for key, cohort_results in results.items():
        name = key[0] if isinstance(key, tuple) else key
        save_evaluation_outputs(cohort_results, predictions[key], settings.get(key, cfg), cohort_name=name)
    elapsed = time.time() - start_time
    print(f'\nRuntime: {int(elapsed // 60)}m {elapsed % 60:.1f}s\n')


if __name__ == '__main__':
    runner()

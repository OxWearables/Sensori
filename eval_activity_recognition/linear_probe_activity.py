"""Participant-grouped logistic probe on HAR embeddings (macro F1 and Cohen's kappa over outer folds).

From the repository root, on the embeddings written by extract_features.py and the prepared dataset folders:

  python -m eval_activity_recognition.linear_probe_activity embeddings/sensori datasets/PAMAP2 datasets/WISDM

For large datasets such as CAPTURE-24, prefix the command with SCIPY_ARRAY_API=1 to fit on CUDA when available.
Use one BLAS thread per process (e.g. OPENBLAS_NUM_THREADS=1) for the CPU part of L-BFGS.
Append --gpus 3 to run independent outer folds on the first three visible GPUs.

With output_dir in config/local/paths.yaml, summaries go to <output_dir>/HAR/<method>.csv, one row per dataset.
Use --output-dir to choose a different folder. Without either setting, results go to <embedding_dir>/probe.csv.
The method is the name of embedding_dir.
BioPM and hand-crafted features are z-scored with each training fold's statistics (BioPM's own evaluation scales its
features; the hand-crafted ones have very different ranges), the other embeddings are probed as they are.
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from sklearn import metrics, preprocessing
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler

from eval.estimators import ClassificationProbe, CudaLogisticRegression, sklearn_cuda_available

# Unscaled embeddings need weaker penalties than z-scored features, so the grid reaches C = 1e4.
LOGISTIC_CV_CS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
SCALED_METHODS = {'biopm', 'handcrafted'}


def activity_estimator():
    cuda = sklearn_cuda_available()
    estimator = CudaLogisticRegression if cuda else LogisticRegression
    return ('sklearn CUDA' if cuda else 'sklearn CPU'), estimator(max_iter=10000, class_weight='balanced')


def load_embeddings(emb_dir: str, emb_name: str, data_dir: str, *, mmap_mode=None):
    x = np.load(os.path.join(emb_dir, emb_name), allow_pickle=True, mmap_mode=mmap_mode)
    if x.ndim != 2:
        raise ValueError(f'Expected embeddings shape [N, F], got {tuple(x.shape)}')
    y = np.load(os.path.join(data_dir, 'Y.npy'), allow_pickle=True)
    pids = np.load(os.path.join(data_dir, 'pid.npy'), allow_pickle=True)
    if not (len(x) == len(y) == len(pids)):
        raise ValueError(f'Length mismatch: embeddings={len(x)}, Y={len(y)}, pids={len(pids)}')
    y = preprocessing.LabelEncoder().fit_transform(y)
    return x, y, pids


def evaluate_embeddings(
    x,
    y,
    pids,
    n_splits: int,
    seed: int,
    use_standard_scaler: bool,
    *,
    only_fold: int | None = None,
) -> list[dict]:
    fold_results = []
    # GridSearchCV clones this per fit, so one unfitted estimator serves every fold.
    backend_name, estimator = activity_estimator()
    print(f'\nUsing {backend_name} for {estimator.__class__.__name__} estimator.')

    # Participant-wise outer folds: every window from a participant stays in one fold.
    n_participants = len(np.unique(pids))
    if n_splits > n_participants:
        print(f'n_splits={n_splits} > participants={n_participants}, using leave-one-subject-out.')
        splitter = LeaveOneGroupOut()
    else:
        splitter = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    for fold, (train_idx, test_idx) in enumerate(splitter.split(pids, groups=pids)):
        if only_fold is not None and fold != only_fold:
            continue
        print(f'Fold {fold + 1}/{splitter.get_n_splits(groups=pids)} | Train: {len(train_idx)} | Test: {len(test_idx)}')

        if use_standard_scaler:
            scaler = StandardScaler()
            x_train = scaler.fit_transform(x[train_idx])
            x_test = scaler.transform(x[test_idx])
        else:
            x_train = x[train_idx]
            x_test = x[test_idx]
        y_train = y[train_idx].ravel()
        train_groups = pids[train_idx]

        if len(np.unique(y_train)) < 2:
            raise ValueError('Inner CV requires at least two classes in y_train.')

        # The shared probe caps the inner folds by the rarest class and by the
        # participant count, and grouped splits keep one participant's windows together.
        # Select C on macro F1 — the metric actually reported below.
        probe = ClassificationProbe(
            estimator,
            tuning={
                'n_splits': 5,
                'param_grid': {'C': LOGISTIC_CV_CS},
                'scoring': 'f1_macro',
                'splitter': GroupKFold,
                'random_state': seed,
            },
        )
        probe.fit(x_train, y_train, groups=train_groups)

        y_pred = probe.probe_fn.predict(x_test)
        fold_results.append(
            {
                'C': float(probe.probe_fn.C),
                'F1_macro': metrics.f1_score(y[test_idx], y_pred, average='macro'),
                'kappa': metrics.cohen_kappa_score(y[test_idx], y_pred),
            }
        )
    return fold_results


def _select_gpu(devices):
    # Each spawned worker retains one CUDA device across folds and datasets.
    torch.cuda.set_device(devices.get())


def _gpu_pool(count):
    ctx = get_context('spawn')
    devices = ctx.SimpleQueue()
    for device in range(count):
        devices.put(device)
    return ProcessPoolExecutor(count, mp_context=ctx, initializer=_select_gpu, initargs=(devices,))


def _gpu_fold(embedding_dir, data_dir, folds, seed, fold):
    print(f'{data_dir.name} | GPU {torch.cuda.current_device()} | outer fold {fold + 1}', flush=True)
    x, y, pids = load_embeddings(embedding_dir, f'{data_dir.name}.npy', data_dir, mmap_mode='r')
    (result,) = evaluate_embeddings(x, y, pids, folds, seed, embedding_dir.name in SCALED_METHODS, only_fold=fold)
    return result


def summarize_results(fold_results: list[dict], dataset: str, label: str) -> pd.DataFrame:
    results_df = pd.DataFrame(fold_results)
    summary_df = results_df[['F1_macro', 'kappa']].agg(['mean', 'std']).unstack().to_frame().T
    summary_df.columns = [f'{metric}_{stat}' for metric, stat in summary_df.columns.to_flat_index()]
    summary_df.insert(0, 'model', label)
    summary_df.insert(0, 'dataset', dataset)

    # The penalty is chosen independently per fold.
    # List what each fold actually picked (collapsed when every fold agrees).
    selected = results_df['C']
    summary_df['C'] = f'{selected.iloc[0]:g}' if selected.nunique() == 1 else ';'.join(f'{c:g}' for c in selected)
    return summary_df


def summary_path(embedding_dir: Path, output_dir: Path | None = None) -> Path:
    if output_dir is None:
        paths = Path(__file__).resolve().parents[1] / 'config/local/paths.yaml'
        root = OmegaConf.load(paths).get('output_dir') if paths.is_file() else None
        if not root:
            return embedding_dir / 'probe.csv'
        output_dir = Path(root) / 'HAR'
    return output_dir.expanduser() / f'{embedding_dir.name}.csv'


def save_summary(summary: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        # A run on a subset of datasets should retain the other rows and their original order.
        previous = pd.read_csv(path, dtype={'C': str})
        if not previous.columns.equals(summary.columns) or not previous['model'].eq(summary['model'].iloc[0]).all():
            raise ValueError(f'Incompatible HAR summary: {path}')
        combined = pd.concat([previous, summary], ignore_index=True)
        latest = combined.drop_duplicates('dataset', keep='last').set_index('dataset')
        summary = latest.loc[combined['dataset'].unique()].reset_index()
    summary.to_csv(path, index=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Participant-grouped logistic probe on HAR embeddings.')
    parser.add_argument('embedding_dir', type=Path, help='<output_root>/<method> written by extract_features.py.')
    parser.add_argument('data_dirs', nargs='+', type=Path, help='Prepared dataset folders, e.g. <data_root>/PAMAP2.')
    parser.add_argument(
        '--output-dir', type=Path,
        help='Folder for <method>.csv. Without this option, use <output_dir>/HAR from config/local/paths.yaml '
             'if configured, otherwise write <embedding_dir>/probe.csv.',
    )
    parser.add_argument('--folds', type=int, default=5, help='Outer participant folds (default: 5).')
    parser.add_argument('--seed', type=int, default=111)
    parser.add_argument('--gpus', type=int, help='Number of GPUs for parallel folds. Requires SCIPY_ARRAY_API=1.')
    args = parser.parse_args(argv)
    if args.gpus is not None:
        if os.environ.get('SCIPY_ARRAY_API') != '1':
            parser.error('Set SCIPY_ARRAY_API=1 before starting Python to use --gpus.')
        if args.gpus < 1:
            parser.error('--gpus must be positive.')
        if args.gpus > torch.cuda.device_count():
            parser.error(f'Requested {args.gpus} GPUs, but {torch.cuda.device_count()} are visible.')

    output = summary_path(args.embedding_dir, args.output_dir)
    summaries = []
    with (_gpu_pool(args.gpus) if args.gpus else nullcontext()) as pool:
        for data_dir in args.data_dirs:
            x, y, pids = load_embeddings(args.embedding_dir, f'{data_dir.name}.npy', data_dir,
                                         mmap_mode='r' if pool else None)
            print(f'{data_dir.name}: {x.shape} embeddings, {len(set(pids))} participants, {len(set(y))} classes')
            if pool is None:
                scale = args.embedding_dir.name in SCALED_METHODS
                results = evaluate_embeddings(x, y, pids, args.folds, args.seed, scale)
            else:
                # Submit all folds together and collect them in split order, including leave-one-subject-out.
                jobs = [pool.submit(_gpu_fold, args.embedding_dir, data_dir, args.folds, args.seed, fold)
                        for fold in range(min(args.folds, len(set(pids))))]
                results = [job.result() for job in jobs]
            summaries.append(summarize_results(results, data_dir.name, label=args.embedding_dir.name))

    summary = pd.concat(summaries, ignore_index=True).round(6)
    save_summary(summary, output)
    print(f'\nSaved -> {output}\n')
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()

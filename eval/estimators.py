"""The estimators of the linear probes (ridge, logistic, Cox) on CPU or GPU, with their inner-CV tuning.

One subclass per model type defines prediction and metrics; an optional
``tuning`` dictionary defines the entire inner-CV search. The shared surface
(``fit`` / ``predict`` / ``test``) lets every caller treat probes uniformly.
"""

import functools
import inspect
import os
import warnings

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from sklearn import config_context
from sklearn.base import BaseEstimator, clone
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold, StratifiedKFold
from sklearn.utils.validation import check_is_fitted
from sksurv.linear_model import CoxPHSurvivalAnalysis
from torchsurv.loss.cox import neg_partial_log_likelihood

from eval.scoring import ClassificationMetrics, CoxMetrics, RegressionMetrics


def _survival_tensors(y: np.ndarray, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """The event indicators and the times of a structured survival target, as TorchSurv reads them.

    Only the order of the times enters the partial likelihood, so they are passed as ranks, with a censoring ranked
    after the events of the same time: that participant is still at risk for them (as in sksurv). TorchSurv otherwise
    decides it by the row order whenever no two events share a time.
    """
    names = np.asarray(y).dtype.names  # a structured array: event, survival time
    # Structured-array fields are strided views; np.asarray de-interleaves each into a contiguous buffer.
    event = np.asarray(y[names[0]], dtype=bool)
    rank = np.unique(np.asarray(y[names[1]]), return_inverse=True)[1]
    return (torch.as_tensor(event, device=device),
            torch.as_tensor(2 * rank + ~event, dtype=torch.float32, device=device))


def _neg_log_partial_likelihood(risk: torch.Tensor, event: torch.Tensor, time: torch.Tensor, ties: str) -> torch.Tensor:
    """TorchSurv's negative log partial likelihood, summed over the events (``event``, ``time``: _survival_tensors)."""
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message=r'Ties in `time` detected;.*')
        return neg_partial_log_likelihood(risk, event, time, ties_method=ties, reduction='sum')


class TorchSurvCoxPHSurvivalAnalysis(BaseEstimator):
    """Linear ridge-penalized Cox PH model optimized with full-batch L-BFGS.

    Minimizes ``(-partial_log_likelihood + alpha * ||coef||^2 / 2) / n_samples``,
    matching :class:`sksurv.linear_model.CoxPHSurvivalAnalysis`. TorchSurv coerces
    its Cox inputs to float32, so this estimator is float32 throughout. Subclassing
    ``BaseEstimator`` gives it ``get_params``/``set_params``, so it clones and tunes
    exactly like the sksurv backend.
    """

    def __init__(
        self,
        alpha: float = 0.0,
        *,
        ties: str = 'breslow',
        n_iter: int = 2000,  # weakly penalized fits on z-scored embeddings need several hundred iterations
        tol: float = 1e-9,
        history_size: int = 20,
        device: str = 'cuda',
    ):
        self.alpha = alpha
        self.ties = ties
        self.n_iter = n_iter
        self.tol = tol
        self.history_size = history_size
        self.device = device

    def fit(self, X: np.ndarray | torch.Tensor, y: np.ndarray):
        """Fit a full-batch linear Cox model and return ``self``."""
        if self.ties not in ('breslow', 'efron'):
            raise ValueError("ties must be 'breslow' or 'efron'.")
        device = torch.device(self.device)  # 'cuda' in the pipeline; tests pass 'cpu'
        # A tensor moves to the device directly, without passing through the host.
        X_t = X.detach() if isinstance(X, torch.Tensor) else torch.as_tensor(np.asarray(X, dtype=np.float32))
        X_t = X_t.to(device=device, dtype=torch.float32)
        event_t, time_t = _survival_tensors(y, device)
        if not event_t.any():
            raise ValueError('Cox regression requires at least one observed event.')
        coef = torch.zeros(X_t.shape[1], dtype=torch.float32, device=device, requires_grad=True)
        n_samples, alpha, n_iter, tol = X_t.shape[0], float(self.alpha), int(self.n_iter), float(self.tol)

        optimizer = torch.optim.LBFGS(
            [coef],
            lr=1.0,
            max_iter=n_iter,
            max_eval=max(n_iter * 2, n_iter + 1),
            tolerance_grad=tol,
            tolerance_change=tol * 0.1,
            history_size=int(self.history_size),
            line_search_fn='strong_wolfe',
        )

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            npll = _neg_log_partial_likelihood(X_t.mv(coef), event_t, time_t, self.ties)
            loss = (npll + 0.5 * alpha * coef.square().sum()) / n_samples
            if not torch.isfinite(loss):
                raise FloatingPointError('TorchSurv Cox objective became non-finite during optimization.')
            loss.backward()
            return loss

        optimizer.step(closure)

        self.coef_ = coef.detach().cpu().numpy().astype(float)
        self.n_features_in_ = X_t.shape[1]
        self.n_iter_ = int(optimizer.state[coef].get('n_iter', 0))
        self.converged_ = self.n_iter_ < n_iter
        if not self.converged_:
            warnings.warn(
                f'TorchSurv Cox hit the {n_iter}-iteration L-BFGS limit; '
                'increase n_iter or improve feature conditioning.',
                RuntimeWarning,
                stacklevel=2,
            )
        return self

    def predict(self, X: np.ndarray | torch.Tensor) -> np.ndarray:
        """Return the Cox linear predictor ``X @ coef_`` (a plain matvec, like sksurv).

        A device tensor keeps the matvec on the device; only the n-vector of risk
        scores crosses to the host, where every survival metric lives.
        """
        check_is_fitted(self)
        if isinstance(X, torch.Tensor):
            coef = torch.as_tensor(self.coef_, dtype=torch.float32, device=X.device)
            return X.detach().to(torch.float32).mv(coef).cpu().numpy().astype(float)
        return np.asarray(X, dtype=np.float32) @ self.coef_


def _cox_inner_cv(estimator, X, y: np.ndarray, folds: list, alphas: list, patience: int | None = None) -> dict:
    """Cross-validated partial likelihood of the alphas for the Cox estimator.

    What ``cv.glmnet(family='cox', grouped=TRUE)`` computes: per alpha, the sum over the folds of the log partial
    likelihood of all rows minus that of the fold's fitting part, at the coefficients fitted without the fold
    (Verweij & van Houwelingen 1993); glmnet reports it as a deviance, -2 times this plus a constant, per participant.
    As in glmnet, an alpha is the same penalty per participant in every fit: a fold's fit uses ``alpha * (its
    participants / all participants)``, since glmnet's lambda is ``alpha / participants``. The likelihoods are
    TorchSurv's, with the estimator's ``ties``, on the device of the features.

    The alphas are fitted from the strongest to the weakest. With ``patience``, the search stops once that many
    alphas in a row have not improved on the best one, unless the best is still the strongest alpha (the curve has
    not started to rise): the weakest penalties, which are the slow fits, are then never fitted. Returns the score of
    every alpha fitted, the strongest first.
    """
    on_device = isinstance(X, torch.Tensor)
    device = X.device if on_device else torch.device('cpu')
    every_row = _survival_tensors(y, device)
    fits = []  # per fold: its fitting rows as the features are indexed, as a tensor, and their survival tensors
    for fitted, _ in folds:
        rows = torch.as_tensor(fitted, device=device)
        fits.append((rows if on_device else fitted, rows, _survival_tensors(y[fitted], device)))
    strongest, scores, best, since_best = max(alphas), {}, None, 0
    for alpha in sorted(alphas, reverse=True):
        scores[alpha] = 0.0
        for (fitted, _), (feature_rows, rows, fitted_survival) in zip(folds, fits, strict=True):
            model = clone(estimator).set_params(alpha=float(alpha) * len(fitted) / len(y))
            model.fit(X[feature_rows], y[fitted])
            risk = torch.as_tensor(model.predict(X), dtype=torch.float32, device=device)
            all_rows = _neg_log_partial_likelihood(risk, *every_row, estimator.ties)
            fitted_rows = _neg_log_partial_likelihood(risk[rows], *fitted_survival, estimator.ties)
            scores[alpha] += float(fitted_rows - all_rows)
        if best is None or scores[alpha] > scores[best]:
            best, since_best = alpha, 0
        else:
            since_best += 1
        if patience and since_best >= patience and best != strongest:
            break
    return scores


def sklearn_cuda_available() -> bool:
    """Whether scikit-learn can fit on CUDA: a visible GPU, and SciPy started with array API support.

    SciPy reads SCIPY_ARRAY_API once, when it is first imported, so the variable has to be set before Python starts.
    """
    return os.environ.get('SCIPY_ARRAY_API') == '1' and torch.cuda.is_available()


def _to_cuda(values) -> torch.Tensor:
    return torch.as_tensor(values, device='cuda', dtype=torch.float64)


class CudaLogisticRegression(LogisticRegression):
    """scikit-learn's logistic regression, its weighted loss and gradient computed on CUDA.

    The fitted arrays are brought back to NumPy, so prediction and GridSearchCV scoring run as on the CPU.
    """

    def fit(self, X, y, sample_weight=None):
        with config_context(array_api_dispatch=True):
            super().fit(_to_cuda(X), y, sample_weight=sample_weight)
        self.coef_, self.intercept_, self.n_iter_ = (
            value.cpu().numpy() for value in (self.coef_, self.intercept_, self.n_iter_)
        )
        return self


class CudaRidge(Ridge):
    """scikit-learn's ridge regression solved on CUDA, its fitted arrays brought back to NumPy."""

    def fit(self, X, y, sample_weight=None):
        with config_context(array_api_dispatch=True):
            super().fit(_to_cuda(X), _to_cuda(y), sample_weight=sample_weight)
        self.coef_, self.intercept_ = (value.cpu().numpy() for value in (self.coef_, self.intercept_))
        return self


def build_estimator(model_class: str, params: dict, backend: str = 'gpu') -> tuple[str, object]:
    """Return ``(backend_name, estimator)`` for a model type: 'classification', 'regression' or 'cox'."""
    if backend not in ('cpu', 'gpu'):
        raise ValueError("backend must be 'cpu' or 'gpu'.")

    params = dict(params)
    if model_class == 'classification':
        params.setdefault('max_iter', 2000)  # solver limit: fixed here, not a setting to tune in the config
    tau = params.pop('tau', None)  # Cox only: the horizon of Uno's C
    if model_class == 'cox' and not (tau is not None and np.isfinite(tau) and tau > 0):
        raise ValueError('probe.cox.tau must be a positive finite number.')

    if model_class == 'cox':
        if backend == 'gpu' and torch.cuda.is_available():
            name, estimator_class = 'torchsurv', TorchSurvCoxPHSurvivalAnalysis
            params['device'] = 'cuda'
        else:
            name, estimator_class = 'sksurv', CoxPHSurvivalAnalysis
            if backend == 'gpu':
                # Python's default warning filter shows this once per model type.
                warnings.warn('backend=gpu requested but CUDA is unavailable for cox; falling back to scikit-survival '
                              'on the CPU.', stacklevel=2)
    else:
        cuda = backend == 'gpu' and sklearn_cuda_available()
        name = 'sklearn CUDA' if cuda else 'sklearn'
        if model_class == 'classification':
            estimator_class = CudaLogisticRegression if cuda else LogisticRegression
        else:
            estimator_class = CudaRidge if cuda else Ridge
            if cuda:
                # The one ridge solver scikit-learn runs on CUDA; exact, as the Cholesky solve it uses on the CPU.
                params.setdefault('solver', 'svd')
        if backend == 'gpu' and not cuda:
            warnings.warn(
                f'backend=gpu requested, but {model_class} fits on CUDA need a GPU and SCIPY_ARRAY_API=1 set before '
                'Python starts; falling back to the CPU.',
                stacklevel=2,
            )

    accepted = inspect.signature(estimator_class).parameters
    estimator = estimator_class(**{key: value for key, value in params.items() if key in accepted})
    return name, estimator


class ProbeMethod:
    """Base probe: wrap an estimator and optionally tune it by inner CV.

    ``tuning=None`` fits the estimator directly. Otherwise ``tuning`` contains
    ``n_splits``, ``param_grid``, ``scoring``, ``splitter``, and optionally
    ``random_state`` (and, for Cox, ``patience``: see :class:`CoxProbe`). The
    splitter is supplied as a class so the fold count can be capped safely after
    the training labels/groups are known. The candidate with the best inner-CV
    score is refitted on the full fold.

    Features may arrive as a NumPy array or as a Torch tensor; ``backend_name``
    decides how they reach the estimator (see :meth:`_features`).
    """

    metrics = None  # subclass sets the scoring.*Metrics class it bootstraps with

    def __init__(self, estimator, tuning: dict | None = None, backend_name: str = 'unknown'):
        self.probe_fn = estimator
        self.tuning = None if tuning is None else dict(tuning)
        self.backend_name = backend_name

    def _features(self, X):
        """Hand features to the estimator in the memory space it reads natively.

        A tensor stays a tensor for the TorchSurv Cox estimator, which fits, tunes and
        predicts on its device. The scikit-learn and scikit-survival estimators get a
        host array, which GridSearchCV slices with NumPy semantics; the CUDA ones move
        each fit's rows to the GPU themselves.
        """
        if not isinstance(X, torch.Tensor) or self.backend_name == 'torchsurv':
            return X
        return X.detach().cpu().numpy()

    def fit(self, X_train, Y_train: np.ndarray, groups: np.ndarray | None = None):
        """Fit the estimator; ``groups`` keeps correlated rows in the same inner-CV fold."""
        self.Y_train_ = Y_train  # Cox training survival target anchors Uno's IPCW weights
        X_train = self._features(X_train)
        if self.tuning is not None:
            self._fit_with_tuning(X_train, Y_train.ravel(), groups)
        else:
            self.probe_fn.fit(X_train, Y_train.ravel())
        return self

    def _inner_cv(self, Y_train: np.ndarray, groups: np.ndarray | None = None):
        """The inner-CV splitter, or the list of its splits for a structured (Cox) target."""
        splitter = self.tuning['splitter']
        inner_folds = int(self.tuning['n_splits'])
        stratify_target = Y_train
        if splitter is GroupKFold:
            inner_folds = min(inner_folds, len(np.unique(groups)))
        elif splitter is StratifiedKFold:
            # Classification stratifies on its labels
            # a structured Cox target stratifies on its first (event) field.
            if Y_train.dtype.names is not None:
                stratify_target = Y_train[Y_train.dtype.names[0]]
            inner_folds = min(inner_folds, int(np.unique(stratify_target, return_counts=True)[1].min()))
        elif splitter is KFold:
            # The regression search is scored by R2, which is undefined for a
            # one-sample validation fold, so keep at least two validation rows.
            min_validation_size = 2 if self.tuning['scoring'] == 'r2' else 1
            inner_folds = min(inner_folds, len(Y_train) // min_validation_size)

        if inner_folds < 2:
            raise ValueError(f'Inner CV requires at least 2 folds, got {inner_folds}.')

        cv = splitter(n_splits=inner_folds, shuffle=True, random_state=self.tuning.get('random_state'))
        if splitter is StratifiedKFold and Y_train.dtype.names is not None:
            # GridSearchCV would otherwise pass the structured survival target
            # directly to StratifiedKFold, which only accepts ordinary labels.
            cv = list(cv.split(np.zeros(len(Y_train)), stratify_target))  # the splits depend on the labels only
        return cv

    def _fit_with_tuning(self, X_train: np.ndarray, Y_train: np.ndarray, groups: np.ndarray | None = None) -> None:
        """Select the regularization strength by inner CV, then refit on the full fold."""
        search = GridSearchCV(
            estimator=self.probe_fn, param_grid=self.tuning['param_grid'], scoring=self.tuning['scoring'],
            cv=self._inner_cv(Y_train, groups), refit=True, n_jobs=1, error_score='raise',
        )
        search.fit(X_train, Y_train, groups=groups)
        if not np.isfinite(search.best_score_):
            raise ValueError('Inner CV produced no finite mean test scores.')
        self.selected_params_ = dict(search.best_params_)
        self.probe_fn = search.best_estimator_

    def unfittable(self, Y_train: np.ndarray) -> str | None:
        """Why this probe cannot be fitted on these training targets (None when it can)."""
        return 'no training samples' if len(Y_train) == 0 else None

    def _too_few_per_class(self, labels: np.ndarray) -> str | None:
        """Inner CV stratifies on ``labels`` and needs two folds: two rows of every class present."""
        stratified = self.tuning is not None and self.tuning['splitter'] is StratifiedKFold
        if stratified and np.unique(labels, return_counts=True)[1].min() < 2:
            return 'inner CV needs at least two participants of each class'
        return None

    def predict(self, X_test) -> tuple:
        """Return point predictions and probabilities when the estimator provides them."""
        X_test = self._features(X_test)
        y_pred = np.asarray(self.probe_fn.predict(X_test)).ravel()
        predict_proba = getattr(self.probe_fn, 'predict_proba', None)
        y_proba = None if predict_proba is None else np.asarray(predict_proba(X_test))
        return y_pred, y_proba

    def test(self, Y_test: np.ndarray, Y_pred: np.ndarray, Y_proba: np.ndarray | None = None) -> dict:
        raise NotImplementedError

    def _bootstrap_data(self, Y_test, Y_pred, Y_proba) -> dict:
        """Model-type-specific arrays forwarded to ``self.metrics`` bootstrap."""
        raise NotImplementedError

    def bootstrap(self, Y_test, Y_pred, Y_proba=None, *, n_bootstrap, seed, batch_size, backend='gpu') -> list[dict]:
        """Per-replicate metric values from the seeded single-model bootstrap, on the GPU or the CPU.

        The metric encoding matches ``test`` exactly, so summarizing this distribution
        (e.g. 2.5/97.5 percentiles) gives a CI around ``test``'s point.
        """
        run = functools.partial(
            self.metrics.bootstrap, **self._bootstrap_data(Y_test, Y_pred, Y_proba),
            n_bootstrap=n_bootstrap, seed=seed, batch_size=batch_size,
        )
        if backend == 'gpu' and torch.cuda.is_available():
            try:
                return run(device='cuda')['model']
            except RuntimeError as error:  # e.g. out of memory
                warnings.warn(f'GPU bootstrap failed ({error}); falling back to the CPU.', stacklevel=2)
        elif backend == 'gpu':
            warnings.warn('bootstrap backend=gpu requested but CUDA is unavailable; falling back to the CPU.',
                          stacklevel=2)
        return run(device='cpu')['model']


class ClassificationProbe(ProbeMethod):
    metrics = ClassificationMetrics

    def unfittable(self, Y_train: np.ndarray) -> str | None:
        return 'needs two classes' if len(np.unique(Y_train)) != 2 else self._too_few_per_class(Y_train)

    def test(self, Y_test: np.ndarray, Y_pred: np.ndarray, Y_proba: np.ndarray | None = None) -> dict:
        # Targets are already 0/1 (the metric kernel enforces this), so labels pass
        # straight through; only the positive-class score column needs extracting.
        return ClassificationMetrics.point(Y_test, Y_pred, np.asarray(Y_proba)[:, 1])

    def _bootstrap_data(self, Y_test, Y_pred, Y_proba) -> dict:
        return {'y_true': Y_test, 'prediction_sets': {'model': (Y_pred, np.asarray(Y_proba)[:, 1])}}


class RegressionProbe(ProbeMethod):
    metrics = RegressionMetrics

    def test(self, Y_test: np.ndarray, Y_pred: np.ndarray, Y_proba: np.ndarray | None = None) -> dict:
        return RegressionMetrics.point(Y_test, Y_pred)

    def _bootstrap_data(self, Y_test, Y_pred, Y_proba) -> dict:
        return {'y_true': Y_test, 'prediction_sets': {'model': (Y_pred, Y_proba)}}


class CoxProbe(ProbeMethod):
    """Cox probe; ``tau`` is the horizon of Uno's C, the metric it is tested with.

    Its inner CV selects alpha by the cross-validated partial likelihood, as ``cv.glmnet`` does for Cox models
    (:func:`_cox_inner_cv`): unlike a concordance index it also rewards the spread of the predicted risks, so it does
    not drift to over-shrunk, poorly calibrated models. ``tuning['patience']`` stops the search early.
    """

    metrics = CoxMetrics

    def __init__(self, estimator, tuning: dict | None = None, backend_name: str = 'unknown', *, tau: float):
        super().__init__(estimator, tuning, backend_name)
        self.tau = tau

    def _fit_with_tuning(self, X_train, Y_train: np.ndarray, groups: np.ndarray | None = None) -> None:
        (parameter, alphas), = self.tuning['param_grid'].items()
        self.cv_scores_ = _cox_inner_cv(
            self.probe_fn, X_train, Y_train, self._inner_cv(Y_train, groups), alphas, self.tuning.get('patience'),
        )
        finite = {alpha: score for alpha, score in self.cv_scores_.items() if np.isfinite(score)}
        if not finite:
            raise ValueError('Inner CV produced no finite scores.')
        # Of equal scores the strongest penalty, as lambda.min of cv.glmnet.
        best = max(finite, key=lambda alpha: (finite[alpha], alpha))
        self.selected_params_ = {parameter: best}
        self.probe_fn = clone(self.probe_fn).set_params(**self.selected_params_).fit(X_train, Y_train)

    def unfittable(self, Y_train: np.ndarray) -> str | None:
        events = Y_train[Y_train.dtype.names[0]]  # censored participants are not required
        return 'needs at least one event' if not events.any() else self._too_few_per_class(events)

    def test(self, Y_test: np.ndarray, Y_pred: np.ndarray, Y_proba: np.ndarray | None = None) -> dict:
        return CoxMetrics.point(self.Y_train_, Y_test, Y_pred, tau=self.tau)

    def _bootstrap_data(self, Y_test, Y_pred, Y_proba) -> dict:
        return {
            'survival_train': self.Y_train_,
            'survival_test': Y_test,
            'prediction_sets': {'model': Y_pred},
            'tau': self.tau,
        }


PROBE_CLASSES = {
    'classification': ClassificationProbe,
    'regression': RegressionProbe,
    'cox': CoxProbe,
}

_TUNING_SPECS = {
    'classification': {'param': 'C', 'scoring': 'roc_auc', 'splitter': StratifiedKFold},
    'regression': {'param': 'alpha', 'scoring': 'r2', 'splitter': KFold},
    'cox': {'param': 'alpha', 'scoring': None, 'splitter': StratifiedKFold},  # scored by _cox_inner_cv
}


def make_probe(cfg: DictConfig, model_class: str) -> ProbeMethod:
    """Build a configured probe, including inner CV when requested."""
    params = OmegaConf.to_container(cfg.probe[model_class], resolve=True)
    cv_grid = params.pop('cv_grid', None)
    patience = params.pop('cv_patience', None)  # Cox only
    backend_name, estimator = build_estimator(model_class, params, cfg.backend)

    tuning = None
    if cfg.probe.inner_cv and cv_grid is not None:
        spec = _TUNING_SPECS[model_class]
        tuning = {
            'n_splits': int(cfg.probe.cv_folds),
            'param_grid': {spec['param']: list(cv_grid)},
            'scoring': spec['scoring'],
            'splitter': spec['splitter'],
            'random_state': cfg.seed,
        }
        if model_class == 'cox':
            tuning['patience'] = patience
    if model_class == 'cox':
        return CoxProbe(estimator, tuning=tuning, backend_name=backend_name, tau=float(params['tau']))
    return PROBE_CLASSES[model_class](estimator, tuning=tuning, backend_name=backend_name)

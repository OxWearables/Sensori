"""Probes: the Cox estimators (TorchSurv on the GPU, scikit-survival on the CPU) and their inner CV against R's glmnet
and the definition of the cross-validated partial likelihood, the same linear probes on the GPU as on the CPU, the
checks that stop a fit, and event-stratified outer folds for sparse Cox targets."""

import os
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sksurv.linear_model import CoxPHSurvivalAnalysis

from eval.cohort import Cohort
from eval.estimators import TorchSurvCoxPHSurvivalAnalysis, _cox_inner_cv, build_estimator, make_probe
from eval.linear_probe import run_kfold_evaluation
from eval.scoring import CoxMetrics


def config(**overrides):
    cfg = OmegaConf.load(Path(__file__).resolve().parents[1] / 'config/config_eval.yaml')
    cfg.backend = 'cpu'
    for key, value in overrides.items():
        OmegaConf.update(cfg, key.replace('__', '.'), value)
    return cfg


def survival(events):
    events = np.asarray(events, dtype=bool)
    time = np.linspace(0.5, 5.5, len(events))
    return np.rec.fromarrays([events, time], names=['events', 'survival_time'])


def survival_data(n=240, seed=0):
    """Features that carry signal and a survival target with censoring and many tied times."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    event_time, censoring_time = rng.exponential(4 / np.exp(X @ [0.8, 0.2, -0.4])), rng.uniform(1, 8, n)
    time = np.ceil(np.minimum(event_time, censoring_time) * 4) / 4  # quarters of a year
    return X, np.rec.fromarrays([event_time <= censoring_time, time], names=['events', 'survival_time'])


def log_partial_likelihood(score, y, rows=slice(None), ties='breslow'):
    """Log partial likelihood of the participants in ``rows``, by its definition: each of the d events of a time is
    compared with everyone at risk (Breslow), the k-th of them less k / d of those d events (Efron)."""
    event, time, score = y['events'][rows], y['survival_time'][rows], np.asarray(score)[rows]
    total = 0.0
    for t in np.unique(time[event]):
        tied = event & (time == t)
        share = np.arange(tied.sum()) / tied.sum() if ties == 'efron' else np.zeros(tied.sum())
        total += score[tied].sum() - np.log(np.exp(score[time >= t]).sum() - share * np.exp(score[tied]).sum()).sum()
    return total


def glmnet_example(ties='breslow'):
    """Sixty participants with tied event times, censorings on event days and five folds, built without random numbers,
    and what R's glmnet 5.0 gives for it at three lambdas:
        fit <- glmnet(X, Surv(time, event), family = "cox", alpha = 0, lambda = c(0.5, 0.05, 0.005),
                      standardize = FALSE, cox.ties = ties, control = list(thresh = 1e-14))
        cv <- cv.glmnet(<the same arguments>, foldid = fold + 1, grouped = TRUE)
    coef(fit) (a row per lambda) and cv$cvm, the cross-validated partial-likelihood deviance per participant.
    """
    i = np.arange(60)
    X = np.column_stack([np.sin(0.7 * i), np.cos(1.3 * i), np.sin(0.4 * i + 1) * np.cos(0.9 * i)])
    event_time = -np.log(((i * 37) % 60 + 0.5) / 60) / np.exp(X @ [0.8, -0.5, 0.3])
    censoring_time = 0.4 + 2.5 * ((i * 23) % 60) / 60
    time = np.ceil(np.minimum(event_time, censoring_time) * 4) / 4
    y = np.rec.fromarrays([event_time <= censoring_time, time], names=['events', 'survival_time'])
    coefficients, deviance = {
        'breslow': ([[0.3099474628, -0.1646238609, -0.0005998874],
                     [0.6884496423, -0.3971496528, 0.1297120072],
                     [0.7913295529, -0.4858876537, 0.2175890040]], [2.5615904647, 2.4875175689, 2.4947546193]),
        'efron': ([[0.3575739431, -0.1894279901, -0.0048632857],
                   [0.8099810803, -0.4643559974, 0.1356182949],
                   [0.9377822068, -0.5703933831, 0.2335895964]], [2.5453096052, 2.4879572472, 2.5102194204]),
    }[ties]
    return X, y, i % 5, (0.5, 0.05, 0.005), np.array(coefficients), np.array(deviance)


# The Cox estimator of each backend, fitted on the CPU here, with how closely its coefficients reach the optimum:
# scikit-survival's Newton solver in float64, and L-BFGS on TorchSurv's partial likelihood, which TorchSurv computes in
# float32 (within about 2e-4 of the float64 optimum, Efron ties being the worst). The float32 likelihood also bounds
# the cross-validated deviance: about 2e-6 per participant from its float64 definition, at the same fits.
COX_ESTIMATORS = {
    'sksurv': (lambda alpha=0.0, ties='breslow': CoxPHSurvivalAnalysis(alpha, ties=ties, tol=1e-12), 1e-7),
    'torchsurv': (lambda alpha=0.0, ties='breslow': TorchSurvCoxPHSurvivalAnalysis(alpha, ties=ties, device='cpu'),
                  5e-4),
}


def inner_folds(X, y, cfg=None):
    cfg = cfg or config()
    return list(StratifiedKFold(cfg.probe.cv_folds, shuffle=True, random_state=cfg.seed).split(X, y['events']))


def tuned_cox_probe(**overrides):
    """The Cox probe with inner CV, its fits driven to a tight tolerance."""
    return make_probe(config(probe__cox__tol=1e-11, **overrides), 'cox')


def test_cox_fits_with_scikit_survival_on_the_cpu_and_with_torchsurv_on_the_gpu(monkeypatch):
    params = {'alpha': 2.0, 'ties': 'efron', 'tau': 5.0}
    name, estimator = build_estimator('cox', params, backend='cpu')
    assert name == 'sksurv' and type(estimator) is CoxPHSurvivalAnalysis
    assert (estimator.alpha, estimator.ties) == (2.0, 'efron')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    name, estimator = build_estimator('cox', params, backend='gpu')
    assert name == 'torchsurv' and type(estimator) is TorchSurvCoxPHSurvivalAnalysis
    assert (estimator.alpha, estimator.ties, estimator.device) == (2.0, 'efron', 'cuda')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.warns(UserWarning, match='CUDA'):
        name, estimator = build_estimator('cox', params, backend='gpu')
    assert name == 'sksurv' and type(estimator) is CoxPHSurvivalAnalysis


def test_censoring_on_the_day_of_an_event_stays_in_its_risk_set_whatever_the_row_order():
    X = np.array([[0.2], [1.0], [-0.7], [0.4]], dtype=np.float32)
    event, time = np.array([True, True, False, True]), np.array([1.0, 2.0, 2.0, 3.0])  # all event times differ
    coefficients = []
    for order in ([0, 1, 2, 3], [0, 2, 1, 3]):  # the event and the censoring of day 2, in either order
        y = np.rec.fromarrays([event[order], time[order]], names=['events', 'survival_time'])
        reference = CoxPHSurvivalAnalysis(alpha=1.0).fit(X[order].astype(float), y).coef_[0]
        fitted = TorchSurvCoxPHSurvivalAnalysis(alpha=1.0, device='cpu').fit(X[order], y).coef_[0]
        np.testing.assert_allclose(fitted, reference, rtol=1e-4)
        coefficients.append(fitted)
    np.testing.assert_allclose(coefficients[0], coefficients[1], rtol=1e-6)


@pytest.mark.parametrize('ties', ['breslow', 'efron'])
def test_torchsurv_cox_matches_scikit_survival_on_tied_times(ties):
    X, y = survival_data()
    for alpha in (0.0, 0.5, 50.0):
        reference = CoxPHSurvivalAnalysis(alpha=alpha, ties=ties, tol=1e-12).fit(X, y)
        fitted = TorchSurvCoxPHSurvivalAnalysis(alpha=alpha, ties=ties, device='cpu').fit(torch.as_tensor(X), y)
        np.testing.assert_allclose(fitted.coef_, reference.coef_, atol=5e-4)  # float32 (see COX_ESTIMATORS)
        np.testing.assert_allclose(fitted.predict(X), reference.predict(X), atol=2e-3)
    with pytest.raises(ValueError, match='ties'):
        TorchSurvCoxPHSurvivalAnalysis(ties='exact', device='cpu').fit(X, y)


@pytest.mark.parametrize('backend', list(COX_ESTIMATORS))
@pytest.mark.parametrize('ties', ['breslow', 'efron'])
def test_cox_fit_and_inner_cv_match_glmnet(ties, backend):
    estimator, tolerance = COX_ESTIMATORS[backend]
    X, y, fold, lambdas, coefficients, deviance = glmnet_example(ties)
    n = len(y)
    alphas = [n * value for value in lambdas]  # glmnet's lambda is the penalty per participant
    for alpha, expected in zip(alphas, coefficients, strict=True):
        np.testing.assert_allclose(estimator(alpha, ties).fit(X, y).coef_, expected, atol=tolerance)
    folds = [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in range(5)]
    if ties == 'breslow':
        scores = _cox_inner_cv(estimator(ties=ties), X, y, folds, alphas)
    else:
        # glmnet 5.0 cross-validates its Efron fits with the Breslow likelihood; the inner CV here uses the Efron
        # likelihood for both (checked against its definition below), so this compares the folds' Efron fits only.
        scores = dict.fromkeys(alphas, 0.0)
        for alpha in alphas:
            for fitted, _ in folds:
                score = estimator(alpha * len(fitted) / n, ties).fit(X[fitted], y[fitted]).predict(X)
                scores[alpha] += log_partial_likelihood(score, y) - log_partial_likelihood(score, y, fitted)
    ours = -2 * np.array([scores[alpha] for alpha in alphas]) / n  # a deviance per participant, up to a constant
    np.testing.assert_allclose(ours - ours[0], deviance - deviance[0], atol=max(tolerance, 5e-6))


def test_the_calibration_slope_is_the_univariate_cox_coefficient_of_scikit_survival():
    X, y = survival_data(seed=2)
    for risk in (X[:, 0], 0.01 * X[:, 0] + 3, -40 * X[:, 2]):  # the scale and the sign of a score are arbitrary
        reference = CoxPHSurvivalAnalysis(alpha=0.0).fit(risk.reshape(-1, 1), y).coef_[0]
        assert CoxMetrics.point(y, y, risk, tau=5.0)['Cal-slope'] == pytest.approx(reference, rel=1e-7)
    no_event = y.copy()
    no_event['events'] = False
    assert np.isnan(CoxMetrics.point(y, no_event, X[:, 0], tau=5.0)['Cal-slope'])
    assert np.isnan(CoxMetrics.point(y, y, np.ones(len(y)), tau=5.0)['Cal-slope'])  # a constant score


@pytest.mark.parametrize('ties', ['breslow', 'efron'])
def test_cross_validated_partial_likelihood_is_what_each_held_out_fold_adds(ties):
    X, y = survival_data()
    probe = tuned_cox_probe(probe__cox__cv_patience=None, probe__cox__ties=ties).fit(torch.as_tensor(X), y)
    expected = {}
    for alpha in probe.tuning['param_grid']['alpha']:
        expected[alpha] = 0.0
        for fitted, _ in inner_folds(X, y):
            per_participant = alpha * len(fitted) / len(y)  # the same penalty per participant as on every row
            model = CoxPHSurvivalAnalysis(per_participant, ties=ties, tol=1e-11)
            score = model.fit(X[fitted], y[fitted]).predict(X)
            all_rows, fitted_rows = (log_partial_likelihood(score, y, rows, ties) for rows in (slice(None), fitted))
            expected[alpha] += all_rows - fitted_rows
    assert set(probe.cv_scores_) == set(expected)  # without patience every alpha is fitted
    # TorchSurv computes the likelihood in float32
    np.testing.assert_allclose([probe.cv_scores_[alpha] for alpha in expected], list(expected.values()), rtol=1e-5)
    best = max(expected, key=expected.get)
    assert probe.selected_params_ == {'alpha': best}
    refit = CoxPHSurvivalAnalysis(best, ties=ties, tol=1e-11).fit(X, y)
    np.testing.assert_allclose(probe.predict(X)[0], refit.predict(X), atol=1e-6)


def test_the_inner_cv_search_stops_early_without_changing_the_choice():
    X, y = survival_data()
    whole, early = (tuned_cox_probe(probe__cox__cv_patience=patience).fit(X, y) for patience in (None, 2))
    grid = sorted(whole.cv_scores_, reverse=True)
    fitted = list(early.cv_scores_)
    assert fitted == grid[:len(fitted)] and len(fitted) < len(grid)  # from the strongest alpha down, then stopped
    best = grid.index(early.selected_params_['alpha'])
    assert early.selected_params_ == whole.selected_params_ and len(fitted) == best + 3  # two alphas past the best

    flat = tuned_cox_probe(probe__cox__cv_patience=2).fit(np.zeros_like(X), y)  # every alpha scores the same
    assert len(flat.cv_scores_) == len(grid)  # no stop while the strongest alpha is still the best
    assert flat.selected_params_ == {'alpha': grid[0]}  # of equal scores the strongest penalty, as glmnet's lambda.min


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')
def test_the_cox_probe_on_the_gpu_matches_scikit_survival_on_the_cpu():
    X, y = survival_data()
    on_gpu = tuned_cox_probe(backend='gpu').fit(torch.as_tensor(X, device='cuda'), y)
    on_cpu = tuned_cox_probe().fit(X, y)
    assert (on_gpu.backend_name, on_cpu.backend_name) == ('torchsurv', 'sksurv')
    assert on_gpu.selected_params_ == on_cpu.selected_params_
    np.testing.assert_allclose(list(on_gpu.cv_scores_.values()), list(on_cpu.cv_scores_.values()), rtol=1e-5)
    np.testing.assert_allclose(on_gpu.predict(torch.as_tensor(X, device='cuda'))[0], on_cpu.predict(X)[0], atol=5e-4)


needs_sklearn_cuda = pytest.mark.skipif(os.environ.get('SCIPY_ARRAY_API') != '1' or not torch.cuda.is_available(),
                                        reason='needs a GPU and SCIPY_ARRAY_API=1 set before Python starts')


@needs_sklearn_cuda
@pytest.mark.parametrize('model_class', ['classification', 'regression'])
def test_the_linear_probes_give_the_same_on_the_gpu_as_on_the_cpu(model_class):
    """On the GPU the probes are scikit-learn's own fits on CUDA: the same inner-CV choice and the same predictions,
    with the balanced class weights of the classification probe (about a quarter of the labels are positive)."""
    rng = np.random.default_rng(4)
    X = rng.normal(size=(600, 8))
    signal = X @ np.linspace(-1, 1, 8)
    noisy = signal + rng.normal(size=600)
    y = (noisy > 1.5).astype(int) if model_class == 'classification' else noisy
    on_gpu = make_probe(config(backend='gpu'), model_class).fit(torch.as_tensor(X, device='cuda'), y)
    on_cpu = make_probe(config(), model_class).fit(X, y)
    assert on_gpu.backend_name == 'sklearn CUDA' and on_cpu.backend_name == 'sklearn'
    assert on_gpu.selected_params_ == on_cpu.selected_params_
    (gpu_pred, gpu_proba), (cpu_pred, cpu_proba) = on_gpu.predict(X), on_cpu.predict(X)
    np.testing.assert_allclose(gpu_pred, cpu_pred, atol=1e-6)
    if model_class == 'classification':
        np.testing.assert_allclose(gpu_proba, cpu_proba, atol=1e-6)


@needs_sklearn_cuda
def test_the_activity_probe_weights_its_classes_on_the_gpu_as_on_the_cpu():
    """Four activity classes of very different sizes, as sleep and MVPA: the balanced class weights move the fit, and
    the CUDA fit moves the same way."""
    from eval_activity_recognition.linear_probe_activity import activity_estimator

    rng = np.random.default_rng(5)
    y = np.repeat([0, 1, 2, 3], [500, 250, 100, 30])
    X = rng.normal(size=(len(y), 6)) + np.eye(4, 6)[y]
    name, estimator = activity_estimator()
    assert name == 'sklearn CUDA'
    on_gpu = estimator.fit(X, y).predict_proba(X)
    on_cpu = LogisticRegression(max_iter=10000, class_weight='balanced').fit(X, y).predict_proba(X)
    unweighted = LogisticRegression(max_iter=10000).fit(X, y).predict_proba(X)
    np.testing.assert_allclose(on_gpu, on_cpu, atol=1e-6)
    assert np.abs(on_cpu - unweighted).max() > 0.1  # the weights matter here, so the check above can see them


def test_the_gpu_backend_falls_back_to_scikit_learn_on_the_cpu_without_array_api_support(monkeypatch):
    monkeypatch.delenv('SCIPY_ARRAY_API', raising=False)
    for model_class, cpu_class in (('classification', LogisticRegression), ('regression', Ridge)):
        with pytest.warns(UserWarning, match='SCIPY_ARRAY_API=1'):
            name, estimator = build_estimator(model_class, {}, backend='gpu')
        assert name == 'sklearn' and type(estimator) is cpu_class


def test_cox_needs_a_positive_tau():
    for tau in (None, 0, float('nan')):
        with pytest.raises(ValueError, match='tau'):
            build_estimator('cox', {'alpha': 1.0, 'tau': tau}, backend='cpu')


def test_a_probe_reports_only_what_would_stop_its_own_fit():
    one_positive = np.array([1] + [0] * 9)
    tuned, fixed = config(probe__inner_cv=True), config(probe__inner_cv=False)
    assert 'inner CV' in make_probe(tuned, 'classification').unfittable(one_positive)
    assert make_probe(fixed, 'classification').unfittable(one_positive) is None
    no_grid = config(probe__inner_cv=True, probe__classification__cv_grid=None)  # inner CV on, this probe has no grid
    assert make_probe(no_grid, 'classification').unfittable(one_positive) is None
    assert make_probe(fixed, 'classification').unfittable(np.zeros(10, int)) == 'needs two classes'
    assert make_probe(fixed, 'regression').unfittable(np.zeros(0)) == 'no training samples'

    assert make_probe(tuned, 'cox').unfittable(survival([1] * 10)) is None  # no censoring is fine
    assert make_probe(fixed, 'cox').unfittable(survival([0] * 10)) == 'needs at least one event'
    assert make_probe(fixed, 'cox').unfittable(survival([1] + [0] * 9)) is None
    assert make_probe(tuned, 'cox').unfittable(survival([1] + [0] * 9)) is not None


def test_cox_outer_folds_are_stratified_on_the_event_and_sparse_targets_are_dropped():
    cfg = config(probe__inner_cv=False)
    rng = np.random.default_rng(3)
    n = 25
    X = torch.as_tensor(rng.normal(size=(n, 2)).astype(np.float32))

    def target(n_events):  # events before the horizon, everyone else censored at the end of follow-up
        events = np.zeros(n)
        events[rng.choice(n, n_events, replace=False)] = 1
        return 'cox', torch.as_tensor(np.column_stack([events, np.where(events == 1, rng.uniform(0.5, 5.5, n), 6.3)]))

    cohort = Cohort(eids=np.arange(n).astype(str), X=X, columns=['a', 'b'],
                    targets={'five_events': target(5), 'one_event': target(1)})
    results, _ = run_kfold_evaluation(cohort, cfg)
    assert list(results) == ['five_events']  # the single-event target is dropped, the run goes on
    assert np.isfinite(results['five_events']['Uno-C']).all() and len(results['five_events']['Uno-C']) == cfg.n_fold

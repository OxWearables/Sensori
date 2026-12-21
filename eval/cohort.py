"""Load aligned tabular features, embeddings, and health targets.

Pandas is the assembly representation only: :func:`load_cohort` hands the evaluation
code a :class:`Cohort` of tensors whose features and targets share one participant
order, so everything downstream selects rows by integer index.

The covariate configuration is read once at import. ``covariate_mappings.json`` is the
single source of truth for which columns are categorical: a column is categorical
exactly when it has a value mapping there. ``covariate_items.json`` therefore only has
to name the columns in each block.
"""

import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

pd.set_option('future.no_silent_downcasting', True)


def _load(filename: str) -> dict:
    with open(os.path.join(os.path.dirname(__file__), '..', 'config', filename), 'r') as f:
        return json.load(f)


_mappings = _load('covariate_mappings.json')
_shared = _mappings.get('shared_mappings', {})


def _encoding(mapping: dict) -> dict:
    """Resolve a ``$ref`` to a shared mapping and turn JSON nulls into ``pd.NA``."""
    if set(mapping) == {'$ref'}:
        mapping = _shared[mapping['$ref']]
    return {value: pd.NA if code is None else code for value, code in mapping.items()}


COVARIATE_MAPPINGS = {field: _encoding(mapping) for field, mapping in _mappings['categorical_mappings'].items()}
CATEGORICAL_COLUMNS = frozenset(COVARIATE_MAPPINGS)

COVARIATE_ITEMS: dict[str, list[str]] = _load('covariate_items.json')


def encode_covariates(data: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Apply configured categorical mappings and numeric conversion.

    Columns without a categorical mapping are treated as continuous and only converted. A categorical column that is
    already numeric (e.g. a 0/1 trait in the UKB table) is kept as is; mappings apply to answer text. Every answer must
    have a mapping (null for answers treated as missing): an answer without one raises.
    """
    encoded = data[columns].copy()
    for column in columns:
        if column in COVARIATE_MAPPINGS and encoded[column].dtype == object:
            unmapped = set(encoded[column].dropna()) - set(COVARIATE_MAPPINGS[column])
            if unmapped:
                raise ValueError(f'{column}: answers without a mapping in config/covariate_mappings.json: '
                                 f'{sorted(unmapped, key=str)}')
            encoded[column] = encoded[column].map(COVARIATE_MAPPINGS[column])
        encoded[column] = pd.to_numeric(encoded[column], errors='coerce')
    return encoded


def _load_caliber_outcomes(caliber_path: str, eids: pd.Index) -> pd.DataFrame:
    """Load long-format disease dates for the selected participants."""
    print('Loading caliber outcomes...')
    dates = pd.read_csv(caliber_path)
    dates['eid'] = dates['eid'].astype(str)
    dates = dates[dates['eid'].isin(eids)]
    dates['eventdate'] = pd.to_datetime(dates['eventdate'], errors='coerce')
    if dates['eventdate'].isna().any():
        raise ValueError(f'{caliber_path!r} has missing or invalid event dates for the selected participants.')
    return dates[['eid', 'phenotype', 'eventdate']].copy()


def _participant_timing(participants: pd.DataFrame) -> pd.DataFrame:
    """Compute wear-start and right-censoring dates."""
    timing = participants[['death_date', 'start_device_wear']].copy()
    timing['start_device_wear'] = timing['start_device_wear'].str.split('T').str[0]
    timing['start_device_wear'] = pd.to_datetime(timing['start_device_wear'], errors='coerce')
    if timing['start_device_wear'].isna().any():
        raise ValueError('Some participants have a missing or invalid start_device_wear.')
    timing['death_date'] = pd.to_datetime(timing['death_date'], errors='coerce')
    timing['right_censoring_date'] = timing['start_device_wear'] + pd.DateOffset(years=6, months=4)
    timing['right_censoring_date'] = timing[['death_date', 'right_censoring_date']].min(axis=1)
    return timing[['start_device_wear', 'right_censoring_date']]


def _build_risk_targets(
    timing: pd.DataFrame, dates: pd.DataFrame, washout_years: float, landmark: bool = False,
) -> dict[str, pd.DataFrame]:
    """Build the row-aligned ``(events, survival_time)`` target of every phenotype in ``dates``, in their order there.

    Participants diagnosed up to ``washout_years`` after the start of wear are excluded. With ``landmark``, so are
    those whose follow-up ended (death) by then, which leaves the participants alive and free of the condition at
    the landmark. They add nothing to the Cox fit or to Uno's C, as no event precedes their censoring.
    """
    if dates.duplicated(['eid', 'phenotype']).any():
        raise ValueError('The outcome table has more than one date for a participant and phenotype.')
    start, end = timing['start_device_wear'], timing['right_censoring_date']
    landmark_date = start + pd.DateOffset(months=round(washout_years * 12))
    follow_up_over = end <= landmark_date
    # One participants x phenotypes table of dates serves every phenotype: a scan of the long table per phenotype
    # took most of the time of loading a cohort.
    event_dates = dates.pivot(index='eid', columns='phenotype', values='eventdate').reindex(timing.index)
    targets = {}
    for phenotype in dates['phenotype'].unique():
        eventdate = event_dates[phenotype]
        events = eventdate <= end
        target = pd.DataFrame({
            'events': events.astype(float),
            'survival_time': (eventdate.where(events, end) - start).dt.days / 365.25,  # to the event or the censoring
        })
        # Excluded participants stay on the cohort index as NaN, so every target shares one row
        # order and selecting a target is a mask rather than a realignment.
        excluded = eventdate <= landmark_date
        target[excluded | follow_up_over if landmark else excluded] = np.nan
        targets[phenotype] = target
    return targets


def _build_risk_target(
    timing: pd.DataFrame, dates: pd.DataFrame, phenotype: str, washout_years: float, landmark: bool = False,
) -> pd.DataFrame:
    """Build one phenotype's target of :func:`_build_risk_targets` (no event for anyone when it has no dates)."""
    dates = dates[dates['phenotype'] == phenotype]
    if dates.empty:  # one missing date keeps the phenotype's column in the table of dates
        dates = pd.DataFrame({'eid': timing.index[:1], 'phenotype': phenotype, 'eventdate': pd.NaT})
    return _build_risk_targets(timing, dates, washout_years, landmark)[phenotype]


def _build_diagnosis_target(timing: pd.DataFrame, dates: pd.DataFrame, phenotype: str) -> pd.DataFrame:
    """Build one row-aligned prevalent-diagnosis target."""
    phenotype_events = dates[dates['phenotype'] == phenotype].set_index('eid')[['eventdate']]
    outcome = timing.join(phenotype_events, how='left')
    outcome['diagnosis'] = (outcome['eventdate'] <= outcome['start_device_wear']).astype(int)
    return outcome[['diagnosis']]


def _subset(table: pd.DataFrame, conditions) -> pd.DataFrame:
    """Rows of ``table`` that meet every condition of a cohort's ``subset`` (config_data.yaml).

    ``{column: value | [values] | {min: a, max: b}}``. A range keeps a <= x < b and either bound may be left out.
    Rows with a missing value in a named column are dropped. A condition that cannot be met raises.
    """
    if OmegaConf.is_config(conditions):
        conditions = OmegaConf.to_container(conditions, resolve=True)
    keep = pd.Series(True, index=table.index)
    for column, condition in conditions.items():
        if isinstance(condition, dict):
            low, high = condition.get('min', -np.inf), condition.get('max', np.inf)
            if not condition or set(condition) - {'min', 'max'} or not low < high:
                raise ValueError(f'subset.{column}: a range is {{min: a, max: b}} with a < b, got {condition}.')
            values = pd.to_numeric(table[column], errors='coerce')
            if values.isna().sum() > table[column].isna().sum():
                raise ValueError(f'subset.{column}: a range needs a numeric column.')
            keep &= values.ge(low) & values.lt(high)
        else:
            allowed = condition if isinstance(condition, list) else [condition]
            present = set(table[column].dropna().unique())
            if set(allowed) - present:
                raise ValueError(f'subset.{column}: {sorted(set(allowed) - present, key=str)} not among its values, '
                                 f'e.g. {sorted(present, key=str)[:20]}.')
            keep &= table[column].isin(allowed)
    if not keep.any():
        raise ValueError(f'subset {conditions} leaves no participants.')
    print(f'  Subset {conditions}: {len(table)} -> {int(keep.sum())} participants')
    return table[keep]


def load_tabular_data(
    data_cfg,
    feature_names: list[str],
    eval_task: str,
    *,
    washout_years: float = 0.5,
    landmark: bool = False,
) -> tuple[pd.DataFrame, dict[str, tuple[str, pd.DataFrame]]]:
    """Load encoded tabular features and row-aligned targets.

    Read requested columns from the master and prepared device tables, joined by eid; a cohort's ``subset`` then
    restricts the participants (see :func:`_subset`). ``washout_years`` and ``landmark`` apply to the risk targets
    only (see :func:`_build_risk_targets`).
    """
    device_header = pd.read_csv(data_cfg.device_path, nrows=0).columns.drop('eid')
    blocks = {
        **COVARIATE_ITEMS,
        'all_devices_hour': [col for col in device_header if col not in COVARIATE_ITEMS['all_devices']],
    }
    columns_by_block = {
        name: ['death_date', 'start_device_wear'] if name in ('risk', 'diagnosis') else blocks.get(name, [name])
        for name in [*feature_names, eval_task] if name != 'embedding'
    }

    feature_columns = list(
        dict.fromkeys(column for name in feature_names if name != 'embedding' for column in columns_by_block[name])
    )
    target_columns = list(dict.fromkeys(columns_by_block[eval_task]))
    subset = data_cfg.get('subset') or {}

    requested_columns = set(feature_columns) | set(target_columns) | set(subset)
    device_columns = sorted(requested_columns & set(device_header))
    # A device trait that the cohort's device table lacks (NHANES has no sleep traits) is missing for everyone.
    absent_columns = sorted((requested_columns & set(COVARIATE_ITEMS['all_devices'])) - set(device_header))
    tabular_columns = sorted(requested_columns - set(device_columns) - set(absent_columns))
    print(f'  Loading {len(tabular_columns)} requested columns from the master tabular table.')

    usecols = ['eid', *tabular_columns]
    master_df = pd.read_csv(data_cfg.tabular_path, usecols=usecols, dtype={'eid': str}).set_index('eid')
    if not master_df.index.is_unique:
        raise ValueError(f'{data_cfg.tabular_path!r} has duplicated eids.')

    if device_columns:
        device_df = pd.read_csv(
            data_cfg.device_path, usecols=['eid', *device_columns], dtype={'eid': str},
        ).set_index('eid')
        master_df = master_df.join(device_df, how='left')
        print(f'  Merged {len(device_columns)} device columns from the prepared table.')
    master_df = master_df.reindex(columns=[*master_df.columns, *absent_columns])
    if subset:
        master_df = _subset(master_df, subset)

    feature_df = encode_covariates(master_df, feature_columns)
    targets = {}

    if eval_task in ('risk', 'diagnosis'):
        dates = _load_caliber_outcomes(data_cfg.caliber_outcome_path, master_df.index)
        timing = _participant_timing(master_df)
        if eval_task == 'risk':
            risk_targets = _build_risk_targets(timing, dates, washout_years, landmark)
            targets = {phenotype: ('cox', target) for phenotype, target in risk_targets.items()}
        else:
            for phenotype in dates['phenotype'].unique():
                targets[phenotype] = ('classification', _build_diagnosis_target(timing, dates, phenotype))
    else:
        target_df = encode_covariates(master_df, target_columns)
        for column in target_df:
            targets[column] = (
                'classification' if column in CATEGORICAL_COLUMNS else 'regression',
                target_df[[column]],
            )

    return feature_df, targets


@dataclass(frozen=True)
class Cohort:
    """One cohort as tensors: features, targets, and the participant index they share.

    Every target spans the whole cohort with NaN where a participant has no value, so
    :meth:`get_data` is one mask and one gather instead of a realignment.
    """

    eids: np.ndarray  # (n,) str
    X: torch.Tensor  # (n, d) float32, NaN = missing
    columns: list[str]
    targets: dict[str, tuple[str, torch.Tensor]]  # name -> (model_class, (n, k) float64)

    def get_data(
        self,
        name: str,
        *,
        require_complete_features: bool,
    ) -> tuple[str, torch.Tensor, np.ndarray, np.ndarray]:
        """Features, target and eids for the rows this target can actually be fitted on.

        ``require_complete_features`` drops rows with any missing feature, which is what
        an evaluation that does not impute needs; imputing runs keep them.
        """
        model_class, y = self.targets[name]
        usable = ~y.isnan().any(dim=1)
        if require_complete_features:
            usable &= self.X.isfinite().all(dim=1)
        rows = torch.nonzero(usable, as_tuple=True)[0]

        values = y[rows].cpu().numpy()
        if model_class == 'cox':
            # sksurv reads the event/time pair out of a structured array by field name.
            target = np.rec.fromarrays(
                [values[:, 0].astype(bool), values[:, 1]],
                names=['events', 'survival_time'],
            )
        else:
            target = values.ravel().astype(np.int64 if model_class == 'classification' else np.float64)
        return model_class, self.X[rows], target, self.eids[rows.cpu().numpy()]


def cohort_config(registry, key: str):
    """One cohort's entry of the data registry, with its key as ``name`` (the name of its embedding file)."""
    entry = OmegaConf.to_container(registry[key], resolve=True)  # resolved in the full registry (${data_registry...})
    unset = [field for field, value in entry.items() if field.endswith('_path') and value is None]
    if unset:
        raise ValueError(f'Set data_registry.{key}.{unset[0]} (config/local/paths.yaml or the command line); '
                         f'unset: {unset}.')
    return OmegaConf.create({**entry, 'name': key})  # a new config: Hydra's registry is struct, so name cannot be added


def load_cohort(
    eval_cfg,
    data_cfg,
    *,
    fit_cohort: Cohort | None = None,
    device: str | torch.device = 'cpu',
) -> Cohort:
    """Load one cohort using evaluation policy from ``eval_cfg`` and paths from ``data_cfg``.

    Pass ``fit_cohort`` when loading a held-out cohort: its columns are laid out to match
    that cohort's, and test-time day limits apply. Omit it when loading the fit set itself.
    """
    outcome_task, feature_names, name = eval_cfg.eval_task, eval_cfg.feature_names, data_cfg.name
    feature_df, targets = load_tabular_data(
        data_cfg, feature_names, outcome_task, washout_years=eval_cfg.probe.cox.washout,
        landmark=eval_cfg.probe.cox.get('landmark', False),  # optional key: +probe.cox.landmark=true
    )

    prefix = getattr(eval_cfg, 'embedding_prefix', '')
    embedding_path = os.path.join(eval_cfg.embedding_dir, f'{prefix}{name}_embs.npy')
    print(f'  Embedding file: {embedding_path}')
    multi_day_test = fit_cohort is not None and eval_cfg.multi_day_consistency
    embeddings, embedding_eids = get_embedding_dataset(
        np.load(embedding_path, allow_pickle=True).item(),
        feature_df.index.tolist(),
        normalise=eval_cfg.normalize_embeddings,
        min_valid_days=eval_cfg.test_minimum_days if multi_day_test else 1,
        used_days=eval_cfg.test_used_days if multi_day_test else None,
    )
    print(f'Validated embeddings for {len(embedding_eids)} participants. Embedding shape: {embeddings.shape}')

    # Every feature set is evaluated on the participants with embeddings; the embedding is joined only as a feature.
    if 'embedding' in feature_names:
        embedding_df = pd.DataFrame(
            embeddings,
            index=embedding_eids.astype(str),
            columns=[f'embed_{idx:04d}' for idx in range(embeddings.shape[1])],
        )
        feature_df = feature_df.join(embedding_df, how='inner')
    else:
        feature_df = feature_df[feature_df.index.isin(embedding_eids)]
        print(f'  Filtered to {len(feature_df)} eids with valid embeddings')

    # One reindex puts every target on the feature index: it both restricts targets to
    # the feature population and fills NaN for participants a target does not cover.
    targets = {
        target_name: (model_class, frame.reindex(feature_df.index))
        for target_name, (model_class, frame) in targets.items()
    }
    print(f'  Feature shape: {feature_df.shape}')

    # disease_targets names the phenotypes to evaluate; null evaluates every phenotype of the outcome table.
    if outcome_task in ('risk', 'diagnosis') and eval_cfg.disease_targets:
        requested = set(map(str, eval_cfg.disease_targets))
        targets = {phenotype: target for phenotype, target in targets.items() if phenotype in requested}

    if fit_cohort is not None:
        feature_order = fit_cohort.columns
        difference = set(feature_order).symmetric_difference(feature_df.columns)
        if difference:
            raise ValueError(f'Feature column mismatch for cohort={name}: {difference}')
        feature_df = feature_df.reindex(columns=feature_order)

    X = torch.as_tensor(feature_df.to_numpy(dtype=np.float32), device=device)
    return Cohort(
        eids=feature_df.index.to_numpy(dtype=str),
        # Infinities are missing measurements: imputed when asked for, dropped otherwise.
        X=X.masked_fill(~X.isfinite(), torch.nan),
        columns=feature_df.columns.tolist(),
        targets={
            target_name: (model_class, torch.as_tensor(frame.to_numpy(dtype=np.float64), device=device))
            for target_name, (model_class, frame) in targets.items()
        },
    )


def get_embedding_dataset(
    embeddings_dict, tabular_eids, normalise=True, min_valid_days: int = 1, used_days: int | None = None,
):
    """Participant features from day embeddings: each day L2-normalized (optional), then the days averaged.

    Participants need at least ``min_valid_days`` days; ``used_days`` averages only their first days. Returns the
    features and their eids, in the order of ``tabular_eids``; participants without an entry are left out.
    Every day of a requested participant must be finite and non-zero.
    """
    if used_days is not None and not 1 <= used_days <= min_valid_days:
        raise ValueError(f'Require 1 <= used_days={used_days} <= min_valid_days={min_valid_days}.')
    X, eids = [], []
    for eid in tabular_eids:
        days = embeddings_dict.get(str(eid))
        if days is None:
            continue
        days = np.asarray(days)
        norms = np.linalg.norm(days, axis=1, keepdims=True)
        if not (np.isfinite(days).all() and norms.all()):
            raise ValueError('Day embeddings with non-finite values or zero norm.')
        if len(days) < min_valid_days:
            continue
        X.append((days[:used_days] / norms[:used_days] if normalise else days[:used_days]).mean(axis=0))
        eids.append(eid)
    if not X:
        raise ValueError('No participant has day embeddings: check the embedding file and the eids.')
    return np.array(X), np.array(eids)

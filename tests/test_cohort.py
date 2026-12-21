"""Cohort loading: tabular blocks aligned with the device table, subsets, day-embedding averaging and load_cohort."""

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from eval.cohort import COVARIATE_ITEMS, get_embedding_dataset, load_cohort, load_tabular_data


@pytest.fixture
def tables(tmp_path):
    master = pd.DataFrame({
        'eid': ['003', '001', '002', '004'],
        'Age': [79, 42, 43, 80],
        'Sex': ['Female', 'Male', 'Female', 'Male'],
        'BMI': [23, 21, 22, 24],
        'acc-overall-avg': [999] * 4,  # Stale device values in the master table.
    })
    devices = pd.DataFrame({column: [20.0, 10.0, 90.0] for column in COVARIATE_ITEMS['all_devices']})
    devices.insert(0, 'eid', ['002', '001', '009'])
    devices['acc-hourOfDay-0-avg'] = [2.0, 1.0, 9.0]
    devices['StepsAdjusted_Hour23'] = [200.0, 100.0, 900.0]
    master_path, device_path = tmp_path / 'master.csv', tmp_path / 'device.csv'
    master.to_csv(master_path, index=False)
    devices.to_csv(device_path, index=False)
    return OmegaConf.create({'tabular_path': str(master_path), 'device_path': str(device_path)})


def test_combined_blocks_preserve_master_order_missing_values_and_device_precedence(tables):
    features, targets = load_tabular_data(tables, ['all_devices', 'all_devices_hour'], 'age_sex_BMI')
    assert features.index.tolist() == ['003', '001', '002', '004']
    assert features.columns.tolist() == [
        *COVARIATE_ITEMS['all_devices'], 'acc-hourOfDay-0-avg', 'StepsAdjusted_Hour23',
    ]
    assert features.loc['001', 'acc-overall-avg'] == 10
    assert features.loc['002', 'StepsAdjusted_Hour23'] == 200
    assert features.loc[['003', '004']].isna().all().all()
    assert targets['Sex'][0] == 'classification'
    assert targets['Age'][0] == 'regression'
    assert targets['Age'][1]['Age'].tolist() == [79, 42, 43, 80]
    assert targets['Age'][1].index.equals(features.index)


def test_fixed_blocks_and_individual_device_columns_keep_requested_order(tables):
    features, targets = load_tabular_data(
        tables, ['accavg_accstd', 'StepsDayAvgAdjusted', 'acc-overall-avg'], 'StepsAdjusted_Hour23',
    )
    assert features.columns.tolist() == ['acc-overall-avg', 'acc-overall-sd', 'StepsDayAvgAdjusted']
    assert features.loc['002'].tolist() == [20.0, 20.0, 20.0]
    model_class, target = targets['StepsAdjusted_Hour23']
    assert model_class == 'regression'
    assert target.loc['001', 'StepsAdjusted_Hour23'] == 100
    assert pd.isna(target.loc['003', 'StepsAdjusted_Hour23'])


def test_available_day_features_and_age_filter_for_a_cohort_without_sleep(tables):
    devices = pd.read_csv(tables.device_path, dtype={'eid': str})
    devices.drop(columns=COVARIATE_ITEMS['all_devices_sleep']).to_csv(tables.device_path, index=False)
    tables.subset = {'Age': {'min': 43, 'max': 80}}
    features, targets = load_tabular_data(
        tables, ['all_devices_accel', 'all_devices_step'], 'all_devices_hour',
    )
    assert features.index.tolist() == ['003', '002']
    assert features.columns.tolist() == [
        *COVARIATE_ITEMS['all_devices_accel'], *COVARIATE_ITEMS['all_devices_step'],
    ]
    assert list(targets) == ['acc-hourOfDay-0-avg', 'StepsAdjusted_Hour23']
    assert targets['StepsAdjusted_Hour23'][1].index.equals(features.index)


def test_embedding_only_features_keep_tabular_target_population(tables):
    features, targets = load_tabular_data(tables, ['embedding'], 'Age')
    assert features.shape == (4, 0)
    assert features.index.tolist() == ['003', '001', '002', '004']
    assert targets['Age'][1].index.equals(features.index)


def test_subset_conditions_select_participants_and_invalid_ones_raise(tables):
    tables.subset = {'Sex': 'Female', 'BMI': {'min': 22.5}}
    features, targets = load_tabular_data(tables, ['embedding'], 'Age')
    assert features.index.tolist() == ['003']
    assert targets['Age'][1].index.equals(features.index)
    tables.subset = {'Sex': ['Female', 'Male'], 'Age': {'max': 43}}
    assert load_tabular_data(tables, ['embedding'], 'BMI')[0].index.tolist() == ['001']
    for subset, message in [
        ({'Sex': 'female'}, 'not among its values'), ({'Sex': {'min': 1}}, 'needs a numeric column'),
        ({'Age': {'minimum': 43}}, 'a range is'), ({'Age': {'min': 80, 'max': 43}}, 'a range is'),
        ({'Age': {'min': 100}}, 'leaves no participants'), ({'Height': 180}, 'Usecols do not match'),
    ]:
        tables.subset = subset
        with pytest.raises(ValueError, match=message):
            load_tabular_data(tables, ['embedding'], 'Age')


def test_days_are_normalized_then_averaged_in_the_order_of_the_requested_eids():
    data = {'b': np.array([[3.0, 0.0], [0.0, 4.0]], dtype=np.float32), 'a': np.array([[0.0, 2.0]], dtype=np.float32)}
    features, eids = get_embedding_dataset(data, ['a', 'missing', 'b'])
    np.testing.assert_array_equal(features, [[0.0, 1.0], [0.5, 0.5]])
    np.testing.assert_array_equal(eids, ['a', 'b'])
    np.testing.assert_array_equal(data['b'], [[3.0, 0.0], [0.0, 4.0]])  # the export is not changed


def test_without_normalization_the_days_are_averaged_as_exported():
    data = {'a': np.array([[3.0, 0.0], [0.0, 4.0]], dtype=np.float32)}
    features, _ = get_embedding_dataset(data, ['a'], normalise=False)
    np.testing.assert_array_equal(features, [[1.5, 2.0]])


def test_used_days_averages_the_first_days_of_participants_with_enough_days():
    data = {'a': np.array([[3.0, 0.0], [0.0, 4.0], [5.0, 0.0]], dtype=np.float32),
            'b': np.array([[0.0, 2.0]], dtype=np.float32)}
    features, eids = get_embedding_dataset(data, ['a', 'b'], min_valid_days=2, used_days=2)
    np.testing.assert_array_equal(features, [[0.5, 0.5]])
    np.testing.assert_array_equal(eids, ['a'])
    with pytest.raises(ValueError, match='used_days'):
        get_embedding_dataset(data, ['a'], min_valid_days=1, used_days=2)


def test_invalid_days_and_unknown_participants_raise():
    zero_day = {'a': np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float32)}
    with pytest.raises(ValueError, match='non-finite values or zero norm'):
        get_embedding_dataset(zero_day, ['a'])
    with pytest.raises(ValueError, match='non-finite values or zero norm'):  # also when that day is not averaged
        get_embedding_dataset(zero_day, ['a'], min_valid_days=2, used_days=1)
    with pytest.raises(ValueError, match='non-finite values or zero norm'):
        get_embedding_dataset({'a': np.array([[1.0, np.nan]], dtype=np.float32)}, ['a'])
    with pytest.raises(ValueError, match='No participant has day embeddings'):
        get_embedding_dataset({'a': np.array([[1.0, 0.0]], dtype=np.float32)}, ['z'])


@pytest.mark.parametrize('lower,expected', [(0, ['2', '3', '4', '5']), (43, ['4', '5'])])
def test_load_cohort_age_range_keeps_79_excludes_80_and_preserves_missing_targets(tmp_path, lower, expected):
    path = tmp_path / 'people.csv'
    pd.DataFrame({'eid': range(1, 8), 'Age': [-1, 0, 42, 43, 79, 80, np.nan],
                  'Sex': ['Male'] * 7, 'BMI': [20, 21, np.nan, 23, 24, 25, 26]}).to_csv(path, index=False)
    device_path = tmp_path / 'devices.csv'
    pd.DataFrame({'eid': range(1, 8)}).to_csv(device_path, index=False)
    days = np.array([[3, 4], [0, 2]], dtype=np.float32)
    np.save(tmp_path / 'nhanes_embs.npy', {str(i): days for i in range(1, 8)})
    cfg = OmegaConf.create({'eval_task': 'age_sex_BMI', 'feature_names': ['embedding'],
                           'embedding_dir': str(tmp_path),
                           'normalize_embeddings': True, 'multi_day_consistency': False,
                           'probe': {'cox': {'washout': 0.5}}})
    data = OmegaConf.create({'name': 'nhanes', 'tabular_path': str(path), 'device_path': str(device_path),
                            'subset': {'Age': {'min': lower, 'max': 80}}})
    cohort = load_cohort(cfg, data)
    _, X, age, eids = cohort.get_data('Age', require_complete_features=True)
    assert eids.tolist() == expected
    assert (age >= lower).all() and (age < 80).all()
    np.testing.assert_allclose(X.numpy(), np.tile([0.3, 0.9], (len(expected), 1)), atol=1e-7)
    _, _, _, bmi_eids = cohort.get_data('BMI', require_complete_features=True)
    assert bmi_eids.tolist() == [eid for eid in expected if eid != '3']

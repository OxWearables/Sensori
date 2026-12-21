"""Download and prepare the public NHANES tabular evaluation data.

    python preprocessing/prepare_tabular_nhanes.py nhanes_download/ nhanes_tabular.csv

The CDC tables are downloaded to <download_dir>/raw_tables/ and reused on later runs.
"""

import argparse
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

CYCLES = {'G': (2011, '2011-2012'), 'H': (2013, '2013-2014')}
PFQ_ITEMS = {  # questionnaire item -> column name
    'PFQ061B': 'Walk 1/4 mile',
    'PFQ061C': 'Walk 10 steps',
    'PFQ061D': 'Stoop/crouch/kneel',
    'PFQ061E': 'Lift/carry',
    'PFQ061F': 'House chores',
    'PFQ061G': 'Prepare meals',
    'PFQ061H': 'Walk between rooms',
    'PFQ061I': 'Stand from chair',
    'PFQ061J': 'Get in/out of bed',
    'PFQ061K': 'Eat with utensils',
    'PFQ061L': 'Dress self',
    'PFQ061M': 'Stand long periods',
    'PFQ061N': 'Sit long periods',
    'PFQ061O': 'Reach overhead',
    'PFQ061P': 'Grasp small objects',
    'PFQ061Q': 'Go out to events',
    'PFQ061R': 'Attend social events',
    'PFQ061S': 'Leisure at home',
    'PFQ061T': 'Push/pull objects',
}
TABLE_COLUMNS = {
    'DEMO': ['SEQN', 'RIDAGEYR', 'RIAGENDR', 'RIDRETH3'],
    'BMX': ['SEQN', 'BMXBMI'],
    'WHQ': ['SEQN', 'WHD010', 'WHD020'],
    'SMQ': ['SEQN', 'SMQ020', 'SMQ040'],
    'ALQ': ['SEQN', 'ALQ101', 'ALQ120Q'],
    'HSQ': ['SEQN', 'HSD010'],
    'PFQ': ['SEQN', 'PFQ049', 'PFQ051', 'PFQ054', 'PFQ057', 'PFQ059', *PFQ_ITEMS],
}


def make_age(data):
    """Extract participant age."""
    return data[['RIDAGEYR']].rename(columns={'RIDAGEYR': 'Age'})


def make_sex(data):
    """Extract participant sex."""
    return data['RIAGENDR'].map({1: 'Male', 2: 'Female'}).to_frame('Sex')


def make_bmi(data):
    """Use measured BMI, falling back to self-reported height and weight."""
    height = data['WHD010'].mask(data['WHD010'].isin([7777, 9999]))
    weight = data['WHD020'].mask(data['WHD020'].isin([7777, 9999]))
    reported_bmi = weight * 0.453592 / (height * 0.0254) ** 2
    return data['BMXBMI'].combine_first(reported_bmi).to_frame('BMI')


def make_ethnicity(data):
    """Group race and Hispanic origin into White and other, the two groups used in every cohort."""
    # RIDRETH3: 3 Non-Hispanic White; 1 Mexican American, 2 other Hispanic, 4 Non-Hispanic Black, 6 Non-Hispanic
    # Asian, 7 other race including multiracial.
    labels = {3: 'White'} | dict.fromkeys([1, 2, 4, 6, 7], 'Other ethnic group')
    return data['RIDRETH3'].map(labels).to_frame('Ethnic background')


def make_smoking(data):
    """Derive current smoking from the lifetime and current-use questions."""
    smoking = pd.Series(pd.NA, index=data.index, dtype='object')
    lifetime_smoker = data['SMQ020'].eq(1)
    smoking[data['SMQ020'].eq(2) | (lifetime_smoker & data['SMQ040'].eq(3))] = 'No'
    smoking[lifetime_smoker & data['SMQ040'].isin([1, 2])] = 'Yes'
    return smoking.to_frame('Smoking status')


def make_alcohol(data):
    """Derive current alcohol use from drinking history and past-year drinking frequency."""
    frequency = data['ALQ120Q'].mask(data['ALQ120Q'].abs().lt(1e-20), 0)
    valid_frequency = frequency.notna() & ~frequency.isin([777, 999])

    current = pd.Series(pd.NA, index=data.index, dtype='object')
    current[frequency.isna() & data['ALQ101'].eq(2)] = 'Never'
    current[frequency.eq(0)] = 'No'
    current[valid_frequency & frequency.gt(0)] = 'Current'
    return current.to_frame('Alcohol drinking status')


def make_self_health(data):
    """Label self-reported general health."""
    labels = {1: 'Excellent', 2: 'Very good', 3: 'Good', 4: 'Fair', 5: 'Poor', 7: 'Refused', 9: "Don't know"}
    return data['HSD010'].map(labels).to_frame('Self-rated health')


def make_physical_function(data):
    """Label physical-function items after applying questionnaire routing."""
    labels = {
        1: 'No difficulty',
        2: 'Some difficulty',
        3: 'Much difficulty',
        4: 'Unable to do',
        5: 'Do not do this activity',
        7: 'Refused',
        9: "Don't know",
    }
    screeners = ['PFQ049', 'PFQ051', 'PFQ054', 'PFQ057', 'PFQ059']
    no_limitation = data['RIDAGEYR'].between(20, 59) & data[screeners].eq(2).all(axis=1)
    # PFQ054 routes equipment users past the two walking items: they are coded as having some difficulty, a lower bound.
    walking_equipment = data['PFQ054'].eq(1)

    output = {}
    for source, target in PFQ_ITEMS.items():
        response = data[source].mask(data[source].isna() & no_limitation, 1)
        if source in {'PFQ061B', 'PFQ061C'}:
            response = response.mask(response.isna() & walking_equipment, 2)
        output[target] = response.map(labels)
    return pd.DataFrame(output, index=data.index)


def _download(raw_dir):
    raw_dir.mkdir(parents=True, exist_ok=True)
    for suffix, (year, _) in CYCLES.items():
        for table in ('PAXHD', *TABLE_COLUMNS):
            path = raw_dir / f'{table}_{suffix}.xpt'
            if not path.exists():
                url = f'https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{path.name}'
                print(f'Downloading {url}')
                urlretrieve(url, path)


def _load_wearable_ids(download_dir):
    cycles = []
    for suffix, (_, label) in CYCLES.items():
        wearable = pd.read_sas(download_dir / 'raw_tables' / f'PAXHD_{suffix}.xpt', format='xport', encoding='utf-8')
        wearable = wearable.loc[wearable['PAXSTS'].eq(1), ['SEQN']].rename(columns={'SEQN': 'eid'})
        wearable.insert(1, 'cycle', label)
        cycles.append(wearable)
    wearable_ids = pd.concat(cycles, ignore_index=True)
    wearable_ids['eid'] = wearable_ids['eid'].astype('int64')
    return wearable_ids.sort_values('eid').reset_index(drop=True)


def prepare_tabular(download_dir, save_path):
    """Download the source tables to download_dir and save the participants with a recording to save_path."""
    download_dir = Path(download_dir)
    _download(download_dir / 'raw_tables')
    data = _load_wearable_ids(download_dir)
    for name, columns in TABLE_COLUMNS.items():
        tables = []
        for suffix, (_, cycle) in CYCLES.items():
            table = pd.read_sas(download_dir / 'raw_tables' / f'{name}_{suffix}.xpt', format='xport')[columns]
            table.insert(1, 'cycle', cycle)
            tables.append(table)
        table = pd.concat(tables, ignore_index=True).rename(columns={'SEQN': 'eid'})
        table['eid'] = table['eid'].astype('int64')
        data = data.merge(table, on=['eid', 'cycle'], how='left', validate='one_to_one')
    makers = (make_age, make_sex, make_bmi, make_ethnicity, make_smoking, make_alcohol, make_self_health,
              make_physical_function)
    output = pd.concat([data[['eid', 'cycle']], *(make(data) for make in makers)], axis=1)
    output.to_csv(save_path, index=False)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description='Download and prepare the public NHANES tabular data.')
    parser.add_argument('download_dir', type=Path, help='Folder for the downloaded CDC tables and the recording list.')
    parser.add_argument('save_path', type=Path, help='Output CSV, e.g. nhanes_tabular.csv.')
    args = parser.parse_args(argv)
    output = prepare_tabular(args.download_dir, args.save_path)
    print(f'Saved {len(output):,} participants to {args.save_path}')


if __name__ == '__main__':
    main()

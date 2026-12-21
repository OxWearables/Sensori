"""Prepare the ELSA tabular evaluation data: one row per wave-10 participant of the accelerometer study.

Reads the ELSA release tables (linked by idauniq), the ID mapping of the accelerometer study and the start date of
each recording, and writes a table with eid (idauniq), Age, Sex, BMI, Ethnic background, Smoking status, Alcohol
drinking status, Self-rated health and the ten mobility items.

    python preprocessing/prepare_tabular_elsa.py elsa_tab/ elsa_id_mapping.csv elsa_recordings.csv elsa_tabular.csv

The release tables are the tab-separated End User Licence files of the UK Data Service (TABLE_COLUMNS,
BIRTH_YEAR_TABLES); the ID mapping links each recording (participantid) to idauniq; the recording table gives each
recording's file-startTime.
"""

import argparse
from pathlib import Path

import pandas as pd

MOBILITY_ITEMS = {  # wave-10 item -> column name
    'hemobwa': 'Walk 100 yards',
    'hemobsi': 'Sit 2 hours',
    'hemobch': 'Stand from chair',
    'hemobcs': 'Climb several flights',
    'hemobcl': 'Climb one flight',
    'hemobst': 'Stoop/crouch/kneel',
    'hemobre': 'Reach above shoulder',
    'hemobpu': 'Push/pull objects',
    'hemobli': 'Lift/carry >10 lb',
    'hemobpi': 'Pick up 5p coin',
}
TABLE_COLUMNS = {
    'wave_10_elsa_data_eul_v4': ['idauniq', 'indsex', 'indobyr', 'weight', 'estwt', 'hehelf', 'hesmk', 'heska', 'scako',
                                 *MOBILITY_ITEMS],
    'wave_11_elsa_nurse_data_eul': ['idauniq', 'height', 'bmival'],
    'gh_elsa_h': ['idauniq', 'r8mbmi', 'raracem'],  # harmonised ELSA: wave-8 BMI and race
}
BIRTH_YEAR_TABLES = {'w1': 'wave_1_core_data_v3', 'w3': 'wave_3_elsa_data_v4'}  # indobyr where wave 10 lacks it


def make_age(data):
    """Age at the start of wear, from the birth year (taken as mid-year) and the recording's start date."""
    birth_year = data['indobyr'].where(data['indobyr'] > 0)
    for wave in BIRTH_YEAR_TABLES:
        birth_year = birth_year.fillna(data[f'indobyr_{wave}'].where(data[f'indobyr_{wave}'] > 0))
    start = data['start_time']
    wear_year = start.dt.year + (start.dt.dayofyear - 1) / 365.25
    return (wear_year - (birth_year + 0.5)).round(3).to_frame('Age')


def make_sex(data):
    """Extract participant sex."""
    return data['indsex'].map({1: 'Male', 2: 'Female'}).to_frame('Sex')


def make_bmi(data):
    """Wave-10 weight (or its estimate) over wave-11 nurse height, then the nurse BMI of wave 11 and of wave 8."""
    height = data['height'].where(data['height'] > 100)
    weight = data['weight'].where(data['weight'] > 30).fillna(data['estwt'].where(data['estwt'] > 30))
    bmi = (weight / (height / 100) ** 2).round(2)
    for column in ('bmival', 'r8mbmi'):
        bmi = bmi.where(bmi.between(10, 80)).fillna(data[column])
    return bmi.where(bmi.between(10, 80)).to_frame('BMI')


def make_ethnicity(data):
    """Label the harmonised race variable with the two groups used in every cohort."""
    return data['raracem'].map({1: 'White', 4: 'Other ethnic group'}).to_frame('Ethnic background')


def make_smoking(data):
    """Derive current cigarette smoking; never-smokers (hesmk 2) are routed past heska and count as No."""
    smoking = pd.Series(pd.NA, index=data.index, dtype='object')
    smoking[data['heska'].eq(1)] = 'Yes'
    smoking[data['heska'].eq(2) | data['hesmk'].eq(2)] = 'No'
    return smoking.to_frame('Smoking status')


def make_alcohol(data):
    """Derive current alcohol use from the drinking frequency of the past 12 months (scako 8: not at all)."""
    current = pd.Series(pd.NA, index=data.index, dtype='object')
    current[data['scako'].between(1, 7)] = 'Current'
    current[data['scako'].eq(8)] = 'No'
    return current.to_frame('Alcohol drinking status')


def make_self_health(data):
    """Label self-reported general health with the value labels of the wave-10 data dictionary."""
    labels = {1: 'Excellent', 2: 'Very good', 3: 'Good', 4: 'Fair', 5: 'Poor', -1: 'Not applicable', -8: "Don't know",
              -9: 'Refused'}
    return data['hehelf'].map(labels).to_frame('Self-rated health')


def make_physical_function(data):
    """Label the mobility items (whether difficulty with each activity was mentioned) as in the data dictionary."""
    labels = {0: 'Not mentioned', 1: 'Mentioned', -1: 'Not applicable', -8: "Don't know", -9: 'Refused'}
    return pd.DataFrame({target: data[source].map(labels) for source, target in MOBILITY_ITEMS.items()})


def _read_table(release_dir, name, columns):
    # round_trip keeps every value exactly as written in the release tables.
    return pd.read_csv(Path(release_dir) / f'{name}.tab', sep='\t', usecols=columns, float_precision='round_trip',
                       low_memory=False)


def prepare_tabular(release_dir, id_map_path, recordings_path, save_path):
    """Join the release tables for the participants with a recording and save them to save_path."""
    ids = pd.read_csv(id_map_path, usecols=['participantid', 'idauniq'])
    recordings = pd.read_csv(recordings_path, usecols=['participant-id', 'file-startTime'])
    recordings['start_time'] = pd.to_datetime(recordings['file-startTime'].str.split(' ').str[0])
    starts = ids.merge(recordings, left_on='participantid', right_on='participant-id', how='left')

    tables = {name: _read_table(release_dir, name, columns) for name, columns in TABLE_COLUMNS.items()}
    data = tables.pop('wave_10_elsa_data_eul_v4')
    data = data[data['idauniq'].isin(ids['idauniq'])]
    for table in tables.values():
        data = data.merge(table, on='idauniq', how='left', validate='one_to_one')
    for wave, name in BIRTH_YEAR_TABLES.items():
        birth_years = _read_table(release_dir, name, ['idauniq', 'indobyr']).rename(
            columns={'indobyr': f'indobyr_{wave}'})
        data = data.merge(birth_years, on='idauniq', how='left', validate='one_to_one')
    data = data.merge(starts[['idauniq', 'start_time']], on='idauniq', how='left', validate='one_to_one')
    for column in ('estwt', 'bmival', 'r8mbmi'):
        data[column] = pd.to_numeric(data[column], errors='coerce')

    makers = (make_age, make_sex, make_bmi, make_ethnicity, make_smoking, make_alcohol, make_self_health,
              make_physical_function)
    output = pd.concat([data['idauniq'].rename('eid'), *(make(data) for make in makers)], axis=1)
    output.to_csv(save_path, index=False)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description='Prepare the ELSA tabular evaluation data.')
    parser.add_argument('release_dir', type=Path, help='Folder of the ELSA release tables (<name>.tab).')
    parser.add_argument('id_map_path', type=Path, help='CSV with participantid (recording) and idauniq.')
    parser.add_argument('recordings_path', type=Path, help='CSV with participant-id and file-startTime per recording.')
    parser.add_argument('save_path', type=Path, help='Output CSV, e.g. elsa_tabular.csv.')
    args = parser.parse_args(argv)
    output = prepare_tabular(args.release_dir, args.id_map_path, args.recordings_path, args.save_path)
    print(f'Saved {len(output):,} participants to {args.save_path}')


if __name__ == '__main__':
    main()

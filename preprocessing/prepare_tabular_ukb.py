"""Prepare the UKB tabular evaluation data: one row per participant of the accelerometer study.

Reads a UK Biobank extract of the accelerometry participants with one column per field and instance, named as the
Research Analysis Platform exports them (e.g. p21001_i0), and writes a table with eid, Age, the baseline answers under
the column names of config/covariate_items.json (as text; config/covariate_mappings.json encodes them), the assessment
centre, and the two dates of the disease follow-up.

    python preprocessing/prepare_tabular_ukb.py ukb_fields.csv ukb_tabular.csv
"""

import argparse
from pathlib import Path

import pandas as pd

BIRTH_FIELDS = ['p34', 'p52']  # year and month of birth, for Age only (UK Biobank releases no birth day)
FIELDS = {  # UK Biobank field (_i0: the baseline assessment) -> column
    'p31': 'Sex',
    'p21001_i0': 'BMI',  # from the measured weight and height
    'p21000_i0': 'Ethnic background',
    'p1239_i0': 'Smoking status',
    'p20117_i0': 'Alcohol drinking status',
    'p2178_i0': 'Self-rated health',
    'p2188_i0': 'Long-standing illness',
    'p1170_i0': 'Getting up easily',
    'p1180_i0': 'Morning chronotype',
    'p1190_i0': 'Nap during day',
    'p1200_i0': 'Sleeplessness',
    'p1220_i0': 'Daytime dozing',
    'p1920_i0': 'Mood swings',
    'p1210_i0': 'Snoring',
    'p4526_i0': 'Happiness',
    'p4717_i0': 'Shortness of breath',
    'p924_i0': 'Brisk walking pace',
    'p2316_i0': 'Wheezing in the chest',
    'p54_i0': 'Assessment centre',
    'p40000_i0': 'death_date',
    'p90010': 'start_device_wear',  # start of the accelerometer recording
}


def make_age(data):
    """Age at the start of wear; UK Biobank releases the birth year and month, so the 15th of the month is used."""
    birth = pd.to_datetime(data['p34'] + '-' + data['p52'] + '-15', format='%Y-%B-%d')  # BIRTH_FIELDS
    start = pd.to_datetime(data['p90010'].str.split('T').str[0])
    return ((start - birth).dt.days / 365.25).to_frame('Age')


def prepare_tabular(fields_path, save_path):
    """Copy the baseline fields of the accelerometry participants from fields_path and save them to save_path."""
    # As text, so every answer and value is kept exactly as written in the extract.
    data = pd.read_csv(fields_path, usecols=['eid', *BIRTH_FIELDS, *FIELDS], dtype=str)
    output = pd.concat([data[['eid']], make_age(data), data[list(FIELDS)].rename(columns=FIELDS)], axis=1)
    output.to_csv(save_path, index=False)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description='Prepare the UKB tabular evaluation data.')
    parser.add_argument('fields_path', type=Path, help='UK Biobank extract with the fields of FIELDS and BIRTH_FIELDS.')
    parser.add_argument('save_path', type=Path, help='Output CSV, e.g. ukb_tabular.csv.')
    args = parser.parse_args(argv)
    output = prepare_tabular(args.fields_path, args.save_path)
    print(f'Saved {len(output):,} participants to {args.save_path}')


if __name__ == '__main__':
    main()

"""Save the response and reset presses for the hypnogram overlay of the demonstrator.

From this folder (only pandas is needed):
    python export_presses.py
    python export_presses.py --table ../../Data/GAMM/09_presses_staged.csv

Writes data/presses.csv (subject, session, event, time in s from the recording start, usable flag), from the presses table
of the GAMM analysis. The times use the same origin as the hypnogram and the exported states.
"""
import argparse
from pathlib import Path

import pandas as pd

from load_results import DATA_DIR


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--table', type=Path, default=Path(__file__).resolve().parents[2] / 'Data' / 'GAMM' / '09_presses_staged.csv')
    args = ap.parse_args()
    p = pd.read_csv(args.table)
    p = p[p.event.isin(['Response', 'Reset'])].dropna(subset=['onset_abs_s'])
    DATA_DIR.mkdir(exist_ok=True)
    p[['subname', 'session', 'event', 'onset_abs_s', 'usable']].sort_values(['subname', 'session', 'onset_abs_s']) \
        .to_csv(DATA_DIR / 'presses.csv', index=False)
    print(f"{(p.event == 'Response').sum()} responses and {(p.event == 'Reset').sum()} resets of {p.subname.nunique()} subjects "
          f"saved in {DATA_DIR / 'presses.csv'}")


if __name__ == '__main__':
    main()

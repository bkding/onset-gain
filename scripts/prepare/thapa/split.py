import argparse
import re
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description='Thapa dev/test split from the trial table, '
                                                 'before any signal is read: the last run of each '
                                                 'session is the test run.')
    parser.add_argument('datatable', help='datatable.csv from prepare/thapa/datatable.py')
    parser.add_argument('runs', help='runs.csv from prepare/thapa/events.py')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t = pd.read_csv(args.datatable, dtype={'EEGFileNumber': str}).dropna(subset=['Run'])
    r = pd.read_csv(args.runs)
    rows = []
    for (sub, ses), g in t.groupby(['sub', 'ses']):
        bids = sorted(r.loc[(r['sub'] == sub) & (r['ses'] == ses), 'run'])
        runs = g.groupby('Run')['EEGFileNumber'].first().sort_index()
        files = [_file_number(x) for x in runs]

        # Run order to BIDS run: EEGFileNumber, or rank order where it is unreadable.
        if any(f is None for f in files):
            assert len(runs) == len(bids), (sub, ses)
            files, how = bids, 'rank (EEGFileNumber unreadable)'
        else:
            how = 'EEGFileNumber'
        assert sorted(files) == bids and files == sorted(files), (sub, ses, files, bids)
        for k, (run, f) in enumerate(zip(runs.index, files)):
            g_run = g[g['Run'] == run]
            rows.append({'sub': int(sub), 'ses': int(ses), 'mat_run': int(run), 'bids_run': f,
                         'split': 'test' if k == len(files) - 1 else 'dev', 'mapped_by': how,
                         'n_trials': len(g_run),
                         'n_valid': int((g_run['TrialDiscardIndex'] == 0).sum())})
    s = pd.DataFrame(rows)
    s.to_csv(out / 'split.csv', index=False)
    n = s.groupby('split')[['n_trials', 'n_valid']].sum()
    print(s.groupby(['sub', 'ses']).apply(
        lambda g: f'{len(g)} runs, test run-{g.loc[g.split == "test", "bids_run"].iloc[0]:04d}',
        include_groups=False).to_string())
    print(n.to_string())
    print(f'test runs {(s.split == "test").sum()} of {len(s)}; '
          f'test valid trials {n.loc["test", "n_valid"] / n["n_valid"].sum():.1%}')
    print('mapped by rank:', s.loc[s['mapped_by'] != 'EEGFileNumber', ['sub', 'ses']]
          .drop_duplicates().values.tolist())


def _file_number(x):
    m = re.fullmatch(r'\s*0*(\d+)\s*', str(x))
    return int(m.group(1)) if m else None


if __name__ == '__main__':
    main()

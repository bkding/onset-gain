import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# Rule.
THR_MAX = 5.0 # cm/s
REASON  = 'threshold above 5 cm/s (sensitivity)'


def main():
    parser = argparse.ArgumentParser(description='WAY labels without trials whose onset threshold '
                                                 'is above 5 cm/s, written next to the audit '
                                                 'labels.')
    parser.add_argument('onsets', help='onsets_audit.csv from prepare/way/onsets.py')
    parser.add_argument('data_root', help='WAY data folder holding P#_onsets_audit.csv')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    data, out = Path(args.data_root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    on   = pd.read_csv(args.onsets)
    drop = (on['threshold'] > THR_MAX) & on['onset'].notna()
    on['onset_audit_strict']  = on['onset'].where(~drop)
    on['reason_audit_strict'] = np.where(drop, REASON, on['reason'].fillna(''))
    for pid, g in on.groupby('pid'):
        audit = pd.read_csv(data / f'P{pid}' / f'P{pid}_onsets_audit.csv')
        m     = audit.merge(g[['run', 'lift', 'onset', 'onset_audit_strict']], on=['run', 'lift'],
                            suffixes=('', '_all'))
        assert len(m) == len(audit) and np.allclose(m['onset'], m['onset_all'], equal_nan=True)
        m[['run', 'lift', 'onset_audit_strict']].rename(
            columns={'onset_audit_strict': 'onset'}).to_csv(
            data / f'P{pid}' / f'P{pid}_onsets_audit_strict.csv', index=False)
    on[drop][['pid', 'run', 'lift', 'block', 'threshold', 'base_mean', 'rt_audit',
              'reason_audit_strict']].to_csv(out / 'exclusions_audit_strict.csv', index=False)
    print(f'audit_strict: {drop.sum()} extra exclusions, '
          f'{on["onset_audit_strict"].isna().sum()} excluded in total')
    print(on[drop].groupby('pid').size().to_string())


if __name__ == '__main__':
    main()

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# Rule.
THR_MAX = 5.0 # cm/s
REASON  = 'threshold above 5 cm/s (sensitivity)'


def main():
    parser = argparse.ArgumentParser(description='WAY labels without trials whose onset threshold '
                                                 'is above 5 cm/s, written next to the v3 labels.')
    parser.add_argument('onsets', help='onsets_v3.csv from onsets_way.py')
    parser.add_argument('data_root', help='WAY data folder holding P#_onsets_v3.csv')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    data, out = Path(args.data_root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    on   = pd.read_csv(args.onsets)
    drop = (on['threshold'] > THR_MAX) & on['onset'].notna()
    on['onset_v3x']  = on['onset'].where(~drop)
    on['reason_v3x'] = np.where(drop, REASON, on['reason'].fillna(''))
    for pid, g in on.groupby('pid'):
        v3 = pd.read_csv(data / f'P{pid}' / f'P{pid}_onsets_v3.csv')
        m  = v3.merge(g[['run', 'lift', 'onset', 'onset_v3x']], on=['run', 'lift'],
                      suffixes=('', '_all'))
        assert len(m) == len(v3) and np.allclose(m['onset'], m['onset_all'], equal_nan=True)
        m[['run', 'lift', 'onset_v3x']].rename(columns={'onset_v3x': 'onset'}).to_csv(
            data / f'P{pid}' / f'P{pid}_onsets_v3x.csv', index=False)
    on[drop][['pid', 'run', 'lift', 'block', 'threshold', 'base_mean', 'rt_v3', 'reason_v3x']] \
        .to_csv(out / 'exclusions_v3x.csv', index=False)
    print(f'v3x: {drop.sum()} extra exclusions, {on["onset_v3x"].isna().sum()} excluded in total')
    print(on[drop].groupby('pid').size().to_string())


if __name__ == '__main__':
    main()

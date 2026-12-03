import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# Exclusion reason.
REASON = 'no BK onset (sensitivity)'


def main():
    parser = argparse.ArgumentParser(description='WAY labels with the Botzer and Karniel onset in '
                                                 'place of v3, written next to the v3 labels.')
    parser.add_argument('onsets_bk', help='onsets_bk.csv from onset_method_way.py')
    parser.add_argument('data_root', help='WAY data folder holding P#_onsets_v3.csv')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    data, out = Path(args.data_root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bk   = pd.read_csv(args.onsets_bk)
    rows = []
    for pid in range(1, 13):
        v3 = pd.read_csv(data / f'P{pid}' / f'P{pid}_onsets_v3.csv')
        g  = bk[bk['pid'] == pid][['run', 'lift', 'v3', 'onset_bk', 'bk_reason']]
        m  = v3.merge(g, on=['run', 'lift'], how='left')
        assert len(m) == len(v3)
        kept = m['onset'].notna()
        assert np.allclose(m.loc[kept & m['v3'].notna(), 'onset'],
                           m.loc[kept & m['v3'].notna(), 'v3'])
        m['onset_v3bk'] = m['onset_bk'].where(kept)
        lost = kept & m['onset_v3bk'].isna()
        m[['run', 'lift', 'onset_v3bk']].rename(columns={'onset_v3bk': 'onset'}).to_csv(
            data / f'P{pid}' / f'P{pid}_onsets_v3bk.csv', index=False)
        rows.append({'pid': pid, 'n_trials': len(m), 'n_v3_kept': int(kept.sum()),
                     'n_v3bk_kept': int(m['onset_v3bk'].notna().sum()),
                     'n_lost': int(lost.sum()),
                     'n_test_or_missing': int(kept.sum() - m['v3'].notna().sum()),
                     'median_bk_minus_v3_ms': 1000 * float(np.nanmedian(m['onset_v3bk']
                                                                        - m['onset']))})
        if lost.any():
            m[lost].assign(pid=pid, reason=REASON).to_csv(out / f'lost_P{pid}.csv', index=False)
    s = pd.DataFrame(rows)
    s.to_csv(out / 'summary.csv', index=False)
    print(s.to_string(index=False))


if __name__ == '__main__':
    main()

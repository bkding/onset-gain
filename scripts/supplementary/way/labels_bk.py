import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from onset_gain.config import PARTICIPANTS

# Exclusion reason.
REASON = 'no BK onset (sensitivity)'


def main():
    parser = argparse.ArgumentParser(description='WAY labels with the Botzer and Karniel onset in '
                                                 'place of the audit onset, written next to the '
                                                 'audit labels.')
    parser.add_argument('onsets_bk', help='onsets_bk.csv from supplementary/way/onset_method.py')
    parser.add_argument('data_root', help='WAY data folder holding P#_onsets_audit.csv')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    data, out = Path(args.data_root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bk   = pd.read_csv(args.onsets_bk)
    rows = []
    for pid in PARTICIPANTS['way']:
        audit = pd.read_csv(data / f'P{pid}' / f'P{pid}_onsets_audit.csv')
        g     = bk[bk['pid'] == pid][['run', 'lift', 'audit', 'onset_bk', 'bk_reason']]
        m     = audit.merge(g, on=['run', 'lift'], how='left')
        assert len(m) == len(audit)
        kept = m['onset'].notna()
        assert np.allclose(m.loc[kept & m['audit'].notna(), 'onset'],
                           m.loc[kept & m['audit'].notna(), 'audit'])
        m['onset_audit_bk'] = m['onset_bk'].where(kept)
        lost = kept & m['onset_audit_bk'].isna()
        m[['run', 'lift', 'onset_audit_bk']].rename(columns={'onset_audit_bk': 'onset'}).to_csv(
            data / f'P{pid}' / f'P{pid}_onsets_audit_bk.csv', index=False)
        rows.append({'pid': pid, 'n_trials': len(m), 'n_audit_kept': int(kept.sum()),
                     'n_audit_bk_kept': int(m['onset_audit_bk'].notna().sum()),
                     'n_lost': int(lost.sum()),
                     'n_test_or_missing': int(kept.sum() - m['audit'].notna().sum()),
                     'median_bk_minus_audit_ms': 1000 * float(np.nanmedian(m['onset_audit_bk']
                                                                        - m['onset']))})
        if lost.any():
            m[lost].assign(pid=pid, reason=REASON).to_csv(out / f'lost_P{pid}.csv', index=False)
    s = pd.DataFrame(rows)
    s.to_csv(out / 'summary.csv', index=False)
    print(s.to_string(index=False))


if __name__ == '__main__':
    main()

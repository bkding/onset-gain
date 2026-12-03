import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from reach_or_cue.online import sign_flip_p

# Rule: part-2 slope SD across simulated streams above this.
SD_MAX = 0.5

# Detectors per slope run.
DETECTORS = {'WAY audit':   ('EMG', 'EEG+EMG', 'EEG'),
             'WAY audit_bk': ('EMG', 'EEG+EMG', 'EEG'),
             'Thapa':    ('EOG', 'EEG')}


def main():
    parser = argparse.ArgumentParser(description='Identifiability of the two-part slope from '
                                                 'simulated streams, and the slope tests with and '
                                                 'without unidentifiable participants.')
    parser.add_argument('--way', required=True, help='slope_twopart folder, WAY audit labels')
    parser.add_argument('--way-bk', required=True, help='slope_twopart folder, WAY audit_bk labels')
    parser.add_argument('--thapa', required=True, help='slope_twopart folder, Thapa')
    parser.add_argument('--kind', choices=('random', 'movement-locked'), default='random',
                        help='simulated stream that defines identifiability')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out, kind = Path(args.out), args.kind
    out.mkdir(parents=True, exist_ok=True)
    runs = {'WAY audit': args.way, 'WAY audit_bk': args.way_bk, 'Thapa': args.thapa}
    sd_rows, test_rows = [], []
    for label, folder in runs.items():
        folder, dets = Path(folder), DETECTORS[label]
        if not (folder / 'twopart.csv').exists():
            print(f'{label}: missing {folder}')
            continue
        sim = pd.concat([pd.read_csv(f) for f in sorted(folder.glob('simulation_P*.csv'))])
        rnd = sim[sim['kind'] == kind]
        sd  = rnd.groupby('pid')['p2_beta'].agg(['std', 'mean', 'count'])
        by  = rnd.groupby(['pid', 'setting'])['p2_beta'].std().unstack()
        sd  = sd.join(by.add_prefix('std_'))
        sd['identifiable'] = sd['std'] <= SD_MAX
        sd_rows.append(sd.assign(run=label).reset_index())
        tp = pd.read_csv(folder / 'twopart.csv')
        for det in dets:
            g = tp[(tp['features'] == det) & tp['p2_beta_used'].notna()].set_index('pid')
            for rule, keep in (('all reported', g.index),
                               ('identifiable only', [p for p in g.index
                                                      if sd['identifiable'].get(p, False)])):
                v = g.loc[keep, 'p2_beta_used'].to_numpy()
                for null in (0.0, 1.0):
                    d = v - null
                    test_rows.append({'run': label, 'detector': det, 'rule': rule,
                                      'null': null, 'n': len(v),
                                      'mean': v.mean() if len(v) else np.nan,
                                      'n_above': int((d > 0).sum()),
                                      'p_two_sided': _flip(d),
                                      'excluded': ';'.join(str(p) for p in g.index
                                                           if p not in list(keep))})
    sds   = pd.concat(sd_rows, ignore_index=True)
    tests = pd.DataFrame(test_rows)
    sds.to_csv(out / f'{kind}_sd.csv', index=False)
    tests.to_csv(out / 'tests.csv', index=False)
    with pd.option_context('display.width', 200, 'display.max_columns', 20,
                           'display.float_format', '{:.3f}'.format):
        print(sds.to_string(index=False))
        print(tests.to_string(index=False))


def _flip(d, n=200000, seed=0):
    if len(d) == 0:
        return np.nan
    if len(d) <= 16:
        return sign_flip_p(d)
    rng   = np.random.default_rng(seed)
    signs = rng.choice((-1, 1), size=(n, len(d)))
    return float(np.mean(np.abs((signs * d).mean(axis=1)) >= abs(d.mean()) - 1e-12))


if __name__ == '__main__':
    main()

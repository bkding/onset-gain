import argparse
from pathlib import Path

import pandas as pd

from reach_or_cue.config import TARGET_FP

# Fixed-delay timer per dataset.
DETECTORS = {'WAY': 'Cue timer', 'Thapa': 'Cue timer', 'Kueper': 'Timer after last movement'}


def main():
    parser = argparse.ArgumentParser(description='Fixed-delay timers thinned at random to 1 false '
                                                 'alarm per minute, along the ROC hull.')
    parser.add_argument('--way', nargs='+', required=True,
                        help='operating_points.csv of pseudo_online_way, then of gao_window_way')
    parser.add_argument('--thapa', required=True,
                        help='operating_points.csv of pseudo_online_thapa')
    parser.add_argument('--kueper', required=True, help='operating_points.csv of window_auc_kueper')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sources = {'WAY': args.way, 'Thapa': [args.thapa], 'Kueper': [args.kueper]}
    rows = []
    for ds, paths in sources.items():
        seen = set()
        for path in paths:
            op = pd.read_csv(path)
            op = op[op['detector'] == DETECTORS[ds]]
            for r in op.itertuples():
                if (r.window, r.pid) in seen:
                    continue
                seen.add((r.window, r.pid))
                # Random thinning by trial moves along the ROC hull: both rates scale by p.
                p = min(1.0, TARGET_FP / r.fp_per_min) if r.fp_per_min > 0 else 1.0
                rows.append({'dataset': ds, 'pid': r.pid, 'window': r.window,
                             'detect_pct': r.detect_pct, 'fp_per_min': r.fp_per_min,
                             'lead_med_ms': r.lead_med_ms, 'keep_fraction': p,
                             'detect_pct_at_1fp': r.detect_pct * p,
                             'fp_per_min_diluted': r.fp_per_min * p})
    df = pd.DataFrame(rows)
    df.to_csv(out / 'timer_dilution.csv', index=False)
    g = df.groupby(['dataset', 'window'])[['detect_pct', 'fp_per_min', 'detect_pct_at_1fp',
                                          'fp_per_min_diluted', 'lead_med_ms']].mean()
    g.to_csv(out / 'timer_dilution_group.csv')
    with pd.option_context('display.width', 200, 'display.float_format', '{:.2f}'.format):
        print(g.to_string())


if __name__ == '__main__':
    main()

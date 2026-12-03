import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from reach_or_cue.online import sign_flip_p

# EEG channel sets compared.
REGIONS = ('central3', 'occipital', 'frontal')


def main():
    parser = argparse.ArgumentParser(description='WAY channel ablation: window-level AUC and '
                                                 'detection with central, occipital and frontal '
                                                 'EEG channels.')
    parser.add_argument('--central-baseline', required=True, help='window_auc_way folder, central')
    parser.add_argument('--central-online', required=True, help='pseudo_online_way folder, central')
    parser.add_argument('--ablation', required=True,
                        help='folder with <region>/baseline and <region>/pseudo_online per region')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out, a = Path(args.out), Path(args.ablation)
    out.mkdir(parents=True, exist_ok=True)
    base   = {'central': Path(args.central_baseline), **{r: a / r / 'baseline' for r in REGIONS}}
    online = {'central': Path(args.central_online), **{r: a / r / 'pseudo_online' for r in REGIONS}}

    # Window-level AUC per participant.
    win = {}
    for r, d in base.items():
        s = pd.read_csv(d / 'subject_auc.csv', index_col='participant')
        win[f'EEG {r}'], win[f'EEG+EMG {r}'] = s['EEG'], s['EEG+EMG']
        if r == 'central':
            win['EMG'], win['Cue (LED on)'] = s['EMG'], s['Cue (LED on)']
    win = pd.DataFrame(win)
    win.to_csv(out / 'window_auc.csv')

    # Event-level operating points, window B.
    ev = {}
    for r, d in online.items():
        o = pd.read_csv(d / 'operating_points.csv')
        o = o[o['window'] == 'B'].set_index(['pid', 'detector'])
        ev[f'EEG {r}'] = o.xs('EEG', level='detector')
        ev[f'Random (EEG {r} rate)'] = o.xs('Random (EEG rate)', level='detector')
        if r == 'central':
            ev['Cue timer'] = o.xs('Cue timer', level='detector')
    ev = pd.concat(ev, names=['detector']).reset_index()
    ev.to_csv(out / 'event_operating_points.csv', index=False)

    # Paired sign-flip tests.
    rows = []
    for x, y in (('EEG central3', 'EEG central'), ('EEG occipital', 'EEG central3'),
                 ('EEG frontal', 'EEG central3'), ('EEG occipital', 'EEG central'),
                 ('EEG frontal', 'EEG central'), ('Cue (LED on)', 'EEG central3')):
        rows.append(_row('window AUC', x, y, (win[x] - win[y]).to_numpy()))
    piv = ev.pivot(index='pid', columns='detector', values='detect_pct')
    for x, y in (('EEG central3', 'EEG central'), ('EEG occipital', 'EEG central3'),
                 ('EEG frontal', 'EEG central3'),
                 ('EEG central3', 'Random (EEG central3 rate)'),
                 ('EEG occipital', 'Random (EEG occipital rate)'),
                 ('EEG frontal', 'Random (EEG frontal rate)')):
        rows.append(_row('detect_pct', x, y, (piv[x] - piv[y]).to_numpy()))
    tests = pd.DataFrame(rows)
    tests.to_csv(out / 'tests.csv', index=False)
    with pd.option_context('display.width', 250, 'display.float_format', '{:.3f}'.format):
        print(win.mean().to_string())
        print(ev.groupby('detector')[['detect_pct', 'lead_med_ms', 'fp_per_min']].mean()
              .to_string())
        print(tests.to_string(index=False))


def _row(quantity, a, b, d):
    d = d[~np.isnan(d)]
    return {'quantity': quantity, 'comparison': f'{a} - {b}', 'n': len(d), 'mean': d.mean(),
            'n_positive': int((d > 0).sum()), 'p_two_sided': sign_flip_p(d)}


if __name__ == '__main__':
    main()

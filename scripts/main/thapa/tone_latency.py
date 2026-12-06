import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Gazea 2026 windows relative to onset.
PRE_MOVE = (-2.0, 0.0)  # s
REST     = (-4.0, -2.0) # s

# Known label problems.
BAD_SESSIONS = {(10, 1)} # (sub, ses), events.tsv tone mismatch


def main():
    parser = argparse.ArgumentParser(description='Thapa start tone to movement onset: spread per '
                                                 'subject and position in the Gazea 2026 windows.')
    parser.add_argument('events_dir', help='folder holding trials.csv from prepare/thapa/events.py')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Trials with one onset.
    trials = pd.read_csv(Path(args.events_dir) / 'trials.csv')
    keep   = ((trials['n_onsets'] == 1)
              & ~trials[['sub', 'ses']].apply(tuple, axis=1).isin(BAD_SESSIONS))
    t      = trials[keep].copy()
    t['latency'] = t['onset'] - t['start']
    print(f'{len(t)} of {len(trials)} trials kept')

    # Tone position in the Gazea windows.
    t['tone_in_pre']  = (-t['latency'] >= PRE_MOVE[0]) & (-t['latency'] < PRE_MOVE[1])
    t['tone_in_rest'] = (-t['latency'] >= REST[0]) & (-t['latency'] < REST[1])
    t.to_csv(out_dir / 'tone_latency.csv', index=False)

    # Per-subject latency spread.
    per_sub = t.groupby('sub')['latency'].agg(
        n='size', median='median',
        iqr=lambda x: x.quantile(0.75) - x.quantile(0.25),
        p05=lambda x: x.quantile(0.05), p95=lambda x: x.quantile(0.95))
    per_sub['tone_in_pre_pct'] = 100 * t.groupby('sub')['tone_in_pre'].mean()
    per_sub.to_csv(out_dir / 'per_subject.csv')

    # Pooled summary.
    q = t['latency'].quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    with pd.option_context('display.float_format', '{:.3f}'.format, 'display.width', 200):
        print('latency quantiles (s):', q.round(3).to_dict())
        print(f'tone inside pre-move window [-2, 0) s: {100 * t["tone_in_pre"].mean():.1f}%')
        print(f'tone inside rest window [-4, -2) s:    {100 * t["tone_in_rest"].mean():.1f}%')
        print(f'latency < 1 s: {100 * (t["latency"] < 1).mean():.1f}%, '
              f'> 4 s: {100 * (t["latency"] > 4).mean():.1f}%')
        print(per_sub.to_string())
        print('median within-subject IQR (s):', round(per_sub['iqr'].median(), 3))

    # Latency histogram.
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(t['latency'], bins=np.arange(0, 8.01, 0.1), color='0.5')
    ax.axvspan(0, 2, color='C3', alpha=0.12, label='tone inside pre-move window [-2, 0) s')
    ax.axvspan(2, 4, color='C0', alpha=0.10, label='tone inside rest window [-4, -2) s')
    ax.set_xlabel('Start tone to movement onset (s)')
    ax.set_ylabel('Trials')
    ax.set_title(f'Thapa 2025, {len(t)} trials, {t["sub"].nunique()} subjects', fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / 'tone_latency.png', dpi=150)


if __name__ == '__main__':
    main()

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from reach_or_cue.config import FEATURE_SETS, G_CUE_GUARD, WINDOW_G, WINDOWS
from reach_or_cue.online import (detect_events, prep_windows, random_events, score_events,
                                 sign_flip_p, timer_delay)

# Windows: name -> (before, after, cue guard).
EVAL_WINDOWS = {'B': (*WINDOWS['B'], None), 'A': (*WINDOWS['A'], None),
                'G': (*WINDOW_G, G_CUE_GUARD)}

# Random references.
N_RANDOM = 100
SEED     = 0

# Paired comparisons: a - b.
PAIRS = (('Cue timer', 'EMG'), ('Cue timer', 'EEG+EMG'), ('EEG+EMG', 'EMG'),
         ('EMG', 'Random (EMG rate)'), ('EEG', 'Random (EEG rate)'))


def main():
    parser = argparse.ArgumentParser(description='Re-score cached pseudo-online triggers under '
                                                 'windows A, B and the Gao 2026 valid interval G.')
    parser.add_argument('online_dir', help='folder holding scores_P#.npz, thresholds_P#.csv and '
                                           'lifts_P#.csv from pseudo_online_way.py')
    parser.add_argument('--participants', default='1,2,3,4,5,6,7,8,9,10,11,12')
    parser.add_argument('--out', default='window_g_out')
    parser.add_argument('--stage', choices=('evaluate', 'summarize'), default='evaluate')
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pids = [int(p) for p in args.participants.split(',')]
    if args.stage == 'evaluate':
        for pid in pids:
            evaluate_participant(Path(args.online_dir), pid, out_dir)
    else:
        summarize(pids, out_dir)


def evaluate_participant(online, pid, out_dir):
    if (out_dir / f'events_P{pid}.csv').exists():
        print(f'P{pid}: cached')
        return
    rng    = np.random.default_rng(SEED + pid)
    scores = np.load(online / f'scores_P{pid}.npz')
    thr    = pd.read_csv(online / f'thresholds_P{pid}.csv')
    events = pd.read_csv(online / f'lifts_P{pid}.csv')
    runs   = sorted(int(k.split('|')[1]) for k in scores.files if k.startswith('t|'))

    rows, delays = [], []
    for run in runs:
        t     = scores[f't|{run}']
        ev    = events[events['run'] == run]
        preps = {name: prep_windows(ev, t, pre, post, guard)
                 for name, (pre, post, guard) in EVAL_WINDOWS.items()}

        # Detectors at the cached thresholds, and rate-matched random streams.
        for fset in FEATURE_SETS:
            th   = float(thr.loc[(thr['held'] == run) & (thr['features'] == fset),
                                 'threshold'].iloc[0])
            trig = detect_events(t, scores[f'{fset}|{run}'], th)
            rows += _score(pid, run, fset, trig, preps)
            rate = len(trig) / ((t[-1] - t[0]) / 60)
            for rep in range(N_RANDOM):
                rows += _score(pid, run, f'Random ({fset} rate)',
                               random_events(rng, rate, t[0], t[-1]), preps, rep)

        # Cue timer, delay chosen per window on the other dev series.
        train = events[events['run'] != run]
        for name, (pre, post, guard) in EVAL_WINDOWS.items():
            d    = timer_delay(train, pre, post, guard or 0.0)
            trig = np.sort(ev['led_on'].dropna().to_numpy() + d)
            rows += _score(pid, run, 'Cue timer', trig, {name: preps[name]})
            delays.append({'pid': pid, 'run': run, 'window': name, 'd': d})
    pd.DataFrame(rows).to_csv(out_dir / f'events_P{pid}.csv', index=False)
    pd.DataFrame(delays).to_csv(out_dir / f'timer_delays_P{pid}.csv', index=False)
    print(f'P{pid}: evaluated runs {runs}', flush=True)


def summarize(pids, out_dir):
    ev = pd.concat([pd.read_csv(out_dir / f'events_P{p}.csv') for p in pids], ignore_index=True)
    ev['leads'] = ev['leads'].fillna('')
    dl = pd.concat([pd.read_csv(out_dir / f'timer_delays_P{p}.csv') for p in pids],
                   ignore_index=True)

    # Per-subject operating points, random reps averaged.
    agg = (ev.groupby(['pid', 'detector', 'window', 'rep'])
             .agg(n_trials=('n_trials', 'sum'), n_hit=('n_hit', 'sum'), n_fp=('n_fp', 'sum'),
                  free_min=('free_min', 'sum'), n_motion=('n_motion', 'sum'),
                  leads=('leads', lambda s: ';'.join(x for x in s if x)))
             .reset_index())
    agg['lead_med_ms'] = agg['leads'].map(
        lambda s: 1000 * np.median(np.array(s.split(';'), float)) if s else np.nan)
    agg['detect_pct']       = 100 * agg['n_hit'] / agg['n_trials']
    agg['fp_per_min']       = agg['n_fp'] / agg['free_min']
    agg['motion_per_trial'] = agg['n_motion'] / agg['n_trials']
    cols    = ['detect_pct', 'lead_med_ms', 'fp_per_min', 'motion_per_trial']
    per_sub = agg.groupby(['pid', 'detector', 'window'])[cols].mean().reset_index()
    per_sub.to_csv(out_dir / 'operating_points.csv', index=False)
    group = per_sub.groupby(['window', 'detector'])[cols].agg(['mean', 'min', 'max'])
    group.to_csv(out_dir / 'operating_points_group.csv')
    delay_sum = dl.groupby('window')['d'].describe()
    delay_sum.to_csv(out_dir / 'timer_delays.csv')

    # Paired sign-flip tests per window.
    tests = []
    for win, g in per_sub.groupby('window'):
        for a, b in PAIRS:
            for col in ('detect_pct', 'lead_med_ms', 'fp_per_min'):
                x = g.pivot(index='pid', columns='detector', values=col)
                d = (x[a] - x[b]).to_numpy()
                tests.append({'window': win, 'test': f'{a} - {b}', 'quantity': col,
                              'mean': np.nanmean(d), 'n_above': int((d > 0).sum()),
                              'n': int((~np.isnan(d)).sum()), 'p_two_sided': sign_flip_p(d)})
    tests = pd.DataFrame(tests)
    tests.to_csv(out_dir / 'tests.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 30,
                           'display.float_format', '{:.3f}'.format):
        print(group.to_string())
        print(delay_sum.to_string())
        print(tests.to_string())
    _plot(per_sub, out_dir)


def _score(pid, run, detector, trig, preps, rep=0):
    rows = []
    for name, p in preps.items():
        r = score_events(trig, p)
        rows.append({'pid': pid, 'run': run, 'detector': detector, 'window': name, 'rep': rep,
                     'n_trials': r['n_trials'], 'n_hit': r['n_hit'], 'n_fp': r['n_fp'],
                     'n_motion': r['n_motion'], 'free_min': r['free_min'],
                     'leads': ';'.join(f'{x:.4f}' for x in r['leads'])})
    return rows


def _plot(per_sub, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    for ax, win in zip(axes, ('B', 'A', 'G')):
        ops = per_sub[per_sub['window'] == win]
        for det, color in (('EMG', 'C0'), ('EEG+EMG', 'C1'), ('EEG', 'C2'), ('Cue timer', 'C3'),
                           ('Random (EEG+EMG rate)', '0.5')):
            g = ops[ops['detector'] == det]
            ax.scatter(g['lead_med_ms'], g['detect_pct'], color=color, s=18,
                       label=f'{det} ({g["detect_pct"].mean():.1f}%, '
                             f'{g["lead_med_ms"].mean():.0f} ms)')
        pre, post, guard = EVAL_WINDOWS[win]
        span = f'[max(LED+{guard:g}, HS-{pre:g}), HS+{post:g}]' if guard else \
               f'[HS-{pre:g}, HS+{post:g}]'
        ax.set_title(f'Window {win}: {span} s', fontsize=9)
        ax.set_xlabel('Median lead before hand start (ms)')
        ax.legend(fontsize=7)
    axes[0].set_ylabel('Detection rate (%)')
    fig.tight_layout()
    fig.savefig(out_dir / 'window_g.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main()

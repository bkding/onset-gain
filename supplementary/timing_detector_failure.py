import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from reach_or_cue.config import MIN_RT, WINDOWS
from reach_or_cue.online import detect_events
from reach_or_cue.way import load_lifts

# Participants: the failing one, then two contrasts.
PIDS = (7, 1, 3)

# Scores shown around the LED.
SPAN = (-3.0, 3.0) # s


def main():
    parser = argparse.ArgumentParser(description='Why the WAY time-model detector fails for P7: '
                                                 'scores around the LED against the threshold.')
    parser.add_argument('data_root')
    parser.add_argument('scores_dir', help='timing_model folder without ICA')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    scores, data, out = Path(args.scores_dir), Path(args.data_root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for pid in PIDS:
        z   = np.load(scores / f'scores_{pid}.npz')
        thr = pd.read_csv(scores / f'thresholds_{pid}.csv')
        thr = thr[thr['model'] == 'Time'].set_index('held')
        ev  = load_lifts(data / f'P{pid}', pid, 'audit')
        for run in sorted(int(k.split('|')[1]) for k in z.files if k.startswith('Time|')):
            t, s = z[f't|{run}'], z[f'Time|{run}']
            th   = float(thr.loc[run, 'threshold'])
            trig = detect_events(t, s, th)
            e    = ev[(ev['run'] == run) & ev['hand_start'].notna() & (ev['rt'] >= MIN_RT)]
            for x in e.itertuples():
                at = lambda tt: float(np.interp(tt, t, s))
                lo, hi = x.hand_start - WINDOWS['B'][0], x.hand_start + WINDOWS['B'][1]
                inwin  = trig[(trig >= lo) & (trig <= hi)]
                before = trig[(trig < lo) & (trig >= lo - 1.0)]
                sel    = (t >= lo) & (t <= hi)
                rows.append({'pid': pid, 'run': run, 'rt': x.rt, 'threshold': th,
                             'score_led_m1': at(x.led_on - 1.0), 'score_led': at(x.led_on),
                             'score_win_start': at(lo), 'score_hs': at(x.hand_start),
                             'max_in_window': s[sel].max() if sel.any() else np.nan,
                             'above_at_window_start': at(lo) >= th,
                             'trigger_1s_before_window': len(before) > 0,
                             'hit': len(inwin) > 0})
    df = pd.DataFrame(rows)
    df.to_csv(out / 'p7_trials.csv', index=False)
    summ = df.groupby('pid').agg(
        n=('hit', 'size'), hit=('hit', 'mean'),
        above_at_start=('above_at_window_start', 'mean'),
        trig_before=('trigger_1s_before_window', 'mean'),
        max_below_thr=('max_in_window', lambda m: np.mean(m < df.loc[m.index, 'threshold'])),
        rt_median=('rt', 'median'), thr_median=('threshold', 'median'))
    summ.to_csv(out / 'p7_summary.csv')
    print(summ.to_string())
    _plot(scores, data, out)


def _plot(scores, data, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, pid in zip(axes, PIDS):
        z   = np.load(scores / f'scores_{pid}.npz')
        thr = pd.read_csv(scores / f'thresholds_{pid}.csv')
        thr = thr[thr['model'] == 'Time'].set_index('held')
        ev  = load_lifts(data / f'P{pid}', pid, 'audit')
        run = sorted(int(k.split('|')[1]) for k in z.files if k.startswith('Time|'))[1]
        t, s = z[f't|{run}'], z[f'Time|{run}']
        e = ev[(ev['run'] == run) & ev['hand_start'].notna()]
        lags = np.arange(SPAN[0], SPAN[1], 0.05)
        for x in e.itertuples():
            ax.plot(lags, np.interp(x.led_on + lags, t, s), color='0.6', lw=0.6)
            ax.plot(x.rt, np.interp(x.hand_start, t, s), 'r.', ms=4)
        ax.axhline(float(thr.loc[run, 'threshold']), color='k', ls='--', lw=1)
        ax.axvline(0, color='C0', lw=0.8)
        ax.set_title(f'P{pid} series {run}: time-model score around LED (red: hand start)')
        ax.set_xlabel('Time from LED on (s)')
    axes[0].set_ylabel('Score (probability)')
    fig.tight_layout()
    fig.savefig(out / 'p7_scores.png', dpi=120)
    plt.close(fig)


if __name__ == '__main__':
    main()

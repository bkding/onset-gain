import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.signal

from reach_or_cue.kueper import load_set, movements

# Accelerometer jerk, as in the Thapa audit.
F_ACC     = 10.0        # Hz, zero-phase low-pass
SMOOTH    = 0.05        # s, centred moving average
ANCHOR    = (-0.5, 1.0) # s around S22, search for the peak
REST      = (-2.0, -1.0) # s before S22
BASE_SD   = 3.0
FLOOR_REL = 0.5         # of the participant's median rest threshold

# Plots.
N_EXAMPLES = 6
PLOT_WIN   = (-2.0, 2.0) # s around S22


def main():
    parser = argparse.ArgumentParser(description='Kueper dev sets: S22, S100 and accelerometer '
                                                 'movement onsets compared.')
    parser.add_argument('data_root', help='EEG_dataset folder')
    parser.add_argument('split', help='split.csv')
    parser.add_argument('--participants')
    parser.add_argument('--out', default='kueper_onsets_out')
    parser.add_argument('--stage', choices=('detect', 'summarize'), default='detect')
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    split = pd.read_csv(args.split)
    pids  = (args.participants.split(',') if args.participants else
             sorted(split['participant'].unique()))
    if args.stage == 'detect':
        for pid in pids:
            detect(Path(args.data_root), split, pid, out_dir)
    else:
        summarize(pids, Path(args.data_root), split, out_dir)


def detect(root, split, pid, out_dir):
    if (out_dir / f'onsets_{pid}.csv').exists():
        print(f'{pid}: cached')
        return
    dev, parts = split[(split['participant'] == pid) & (split['split'] == 'dev')], []
    runs = []
    for r in dev.itertuples():
        d = load_set(root, r.file)
        runs.append((r.set, movements(d['markers']), jerk(d['acc']['sig'], d['acc']['fs']),
                     d['acc']['fs']))
    rest  = np.concatenate([[_rest(j, fs, t) for t in mv['s22']] for _, mv, j, fs in runs])
    floor = FLOOR_REL * np.nanmedian(rest)
    for s, mv, j, fs in runs:
        rows = [_audit(j, fs, t, floor) for t in mv['s22']]
        parts.append(pd.concat([mv, pd.DataFrame(rows)], axis=1).assign(participant=pid, set=s))
    t = pd.concat(parts, ignore_index=True)
    t.to_csv(out_dir / f'onsets_{pid}.csv', index=False)
    print(f'{pid}: dev sets {sorted(dev["set"])}, {len(t)} movements', flush=True)


def summarize(pids, root, split, out_dir):
    t = pd.concat([pd.read_csv(out_dir / f'onsets_{p}.csv') for p in pids], ignore_index=True)
    t = t[~t['error']]
    t['s100_minus_s22'] = t['s100'] - t['s22']
    t['acc_minus_s22']  = t['acc_onset'] - t['s22']
    t['acc_minus_s100'] = t['acc_onset'] - t['s100']
    t.to_csv(out_dir / 'onsets.csv', index=False)
    cols = {}
    for c in ('s100_minus_s22', 'acc_minus_s22', 'acc_minus_s100'):
        cols[f'{c}_n']   = (c, lambda s: int(s.notna().sum()))
        cols[f'{c}_med'] = (c, lambda s: 1000 * s.median())
        cols[f'{c}_q25'] = (c, lambda s: 1000 * s.quantile(0.25))
        cols[f'{c}_q75'] = (c, lambda s: 1000 * s.quantile(0.75))
    per = t.groupby('participant').agg(**cols)
    per['s100_later_pct'] = 100 * t.groupby('participant')['s100_minus_s22'].apply(
        lambda s: (s > 0).sum() / max(s.notna().sum(), 1))
    per['acc_excluded'] = t.groupby('participant')['acc_reason'].apply(
        lambda s: int(s.notna().sum()))
    per.to_csv(out_dir / 'per_participant.csv')
    late = t[t['s100_minus_s22'] > 0]
    with pd.option_context('display.width', 250, 'display.max_columns', 30,
                           'display.float_format', '{:.0f}'.format):
        print(per.to_string())
        print(f'S100 later than S22: {len(late)} of {t["s100"].notna().sum()} movements; '
              f'median {1000 * late["s100_minus_s22"].median():.0f} ms')
        print('acc exclusions:', t['acc_reason'].value_counts().to_dict())
    _plot(t, root, split, out_dir)


def jerk(acc, fs):
    a = scipy.signal.sosfiltfilt(scipy.signal.butter(4, F_ACC, fs=fs, output='sos'), acc, axis=0)
    j = np.r_[0.0, np.linalg.norm(np.diff(a, axis=0), axis=1)] * fs
    k = int(round(SMOOTH * fs))
    return np.convolve(j, np.ones(k) / k, mode='same')


def _rest(j, fs, t):
    a, b = int(round((t + REST[0]) * fs)), int(round((t + REST[1]) * fs))
    return j[a:b].mean() + BASE_SD * j[a:b].std() if a >= 0 else np.nan


def _audit(j, fs, t22, floor):
    out = {'acc_onset': np.nan, 'acc_anchor': np.nan, 'acc_threshold': np.nan, 'acc_reason': None}
    thr = _rest(j, fs, t22)
    if np.isnan(thr):
        out['acc_reason'] = 'no rest'
        return out
    thr = max(floor, thr)
    i0, i1 = int(round((t22 + ANCHOR[0]) * fs)), int(round((t22 + ANCHOR[1]) * fs))
    seg = j[i0:i1]
    k   = int(np.argmax(seg))
    out['acc_threshold'], out['acc_anchor'] = thr, (i0 + k) / fs
    if seg[k] <= thr:
        out['acc_reason'] = 'peak not above rest'
        return out

    # Backward from the peak to the first sample below threshold.
    lo    = int(round((t22 + REST[1]) * fs))
    back  = j[lo:i0 + k + 1]
    below = np.flatnonzero(back < thr)
    if len(below) == 0:
        out['acc_reason'] = 'moving before'
        return out
    out['acc_onset'] = (lo + below[-1] + 1) / fs
    return out


def _plot(t, root, split, out_dir):
    rng   = np.random.default_rng(0)
    picks = t[t['s100'].notna()]
    picks = picks.iloc[rng.choice(len(picks), min(N_EXAMPLES, len(picks)), replace=False)]
    late  = t[t['s100_minus_s22'] > 0].nlargest(N_EXAMPLES, 's100_minus_s22')
    fig, axes = plt.subplots(2, N_EXAMPLES, figsize=(3 * N_EXAMPLES, 5.4))
    cache = {}
    for row, sel in enumerate((picks, late)):
        for ax, e in zip(axes[row], sel.itertuples()):
            key = (e.participant, e.set)
            if key not in cache:
                f = split[(split['participant'] == e.participant) & (split['set'] == e.set)]
                d = load_set(root, f['file'].iloc[0])
                cache = {key: (jerk(d['acc']['sig'], d['acc']['fs']), d['acc']['fs'])}
            j, fs = cache[key]
            i0, i1 = (int(round((e.s22 + w) * fs)) for w in PLOT_WIN)
            ax.plot(np.arange(i0, i1) / fs - e.s22, j[i0:i1], color='0.2', lw=0.8)
            for x, c, name in ((0, 'C0', 'S22'), (e.s100 - e.s22, 'C3', 'S100'),
                               (e.acc_onset - e.s22, 'C2', 'acc')):
                if np.isfinite(x):
                    ax.axvline(x, color=c, lw=1, label=name)
            ax.set_title(f'{e.participant} set {e.set}', fontsize=8)
            ax.tick_params(labelsize=6)
    axes[0, 0].legend(fontsize=6)
    axes[0, 0].set_ylabel('random movements', fontsize=8)
    axes[1, 0].set_ylabel('S100 latest after S22', fontsize=8)
    fig.text(0.5, 0.0, 'Time from S22 (s); jerk of the built-in amplifier accelerometer '
             '(placement not documented).', ha='center', fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out_dir / 'examples.png', dpi=140)
    plt.close(fig)


if __name__ == '__main__':
    main()

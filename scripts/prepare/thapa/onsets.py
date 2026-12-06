import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from onset_gain.config import PARTICIPANTS
from onset_gain.onsets import jerk, lowpass_acc
from onset_gain.thapa import FS, load_events, load_run

# Rate of change of the low-passed acceleration (jerk magnitude).
BASE      = 0.5  # s, rest before the reference event
BASE_SD   = 3.0
FLOOR_REL = 0.5  # of the subject's median baseline threshold
ANCHOR    = 0.5  # of the largest posture deviation, first main movement
BASE_MAX  = 5.0  # x the subject's median baseline threshold, moving before the tone

# Audit summaries.
BIG_DIFF = 0.1                                   # s
RT_EDGES = (0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 12.0) # s, start tone to onset

# Plots.
N_EXAMPLES = 8
INK_2      = '#52514e'
SURFACE    = '#fcfcfb'
C_LABEL    = '#d6402a'
C_AUDIT    = '#2a78d6'


def main():
    parser = argparse.ArgumentParser(description='Thapa dev runs: accelerometer audit of the '
                                                 'dataset movement onsets and cup-return '
                                                 'detection.')
    parser.add_argument('data_root', help='extracted BIDS folder')
    parser.add_argument('table', help='datatable.csv of all sessions')
    parser.add_argument('split', help='split.csv with dev and test runs')
    parser.add_argument('--subjects', default=','.join(str(s) for s in PARTICIPANTS['thapa']))
    parser.add_argument('--out', default='thapa_onsets_out')
    parser.add_argument('--stage', choices=('detect', 'summarize'), default='detect')
    parser.add_argument('--holdout', choices=('test',),
                        help='label the test runs with the dev floor (once, at unblinding)')
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    subs  = [int(s) for s in args.subjects.split(',')]
    table = pd.read_csv(args.table, dtype={'EEGFileNumber': str}).dropna(subset=['Run'])
    split = pd.read_csv(args.split)
    if args.stage == 'detect':
        for sub in subs:
            detect_subject(Path(args.data_root), table, split, sub, out_dir,
                           args.holdout == 'test')
    else:
        summarize(subs, Path(args.data_root), out_dir)


def detect_subject(root, table, split, sub, out_dir, test=False):
    name = f'events_{"test_" if test else ""}sub{sub:02d}.csv'
    if (out_dir / name).exists():
        print(f'sub-{sub:02d}: cached')
        return
    dev  = split[(split['sub'] == sub) & (split['split'] == 'dev')]
    runs = [_accel(root, table, sub, r) for r in dev.itertuples()]

    # Subject floor from the pre-tone baselines of the dev runs.
    base_thr = np.concatenate([[_rest_level(j, e.tone) for e in ev.itertuples()]
                               for _, ev, j, _ in runs])
    floor, base_max = FLOOR_REL * np.nanmedian(base_thr), BASE_MAX * np.nanmedian(base_thr)

    # Test runs at unblinding, with the dev floor.
    if test:
        held = split[(split['sub'] == sub) & (split['split'] == 'test')]
        runs = [_accel(root, table, sub, r) for r in held.itertuples()]

    parts = []
    for r, ev, j, a in runs:
        nxt  = np.r_[ev['tone'].to_numpy()[1:], np.nan]
        rows = []
        for e, n in zip(ev.itertuples(), nxt):
            rows.append({**_audit(j, a, e.tone, e.end, floor, base_max),
                         **_return(j, a, e.end, n, floor)})
        part = pd.concat([ev, pd.DataFrame(rows)], axis=1)
        part.insert(0, 'run', r.bids_run)
        part.insert(0, 'mat_run', r.mat_run)
        part.insert(0, 'ses', r.ses)
        part.insert(0, 'sub', sub)
        parts.append(part)
        print(f'sub-{sub:02d} ses-{r.ses:02d} run-{r.bids_run:04d}: {len(ev)} trials', flush=True)
    t = pd.concat(parts, ignore_index=True)
    t['floor'] = floor
    t['label_minus_audit'] = t['onset'] - t['audit_onset']
    t.to_csv(out_dir / name, index=False)
    print(f'sub-{sub:02d}: dev runs {sorted(dev["bids_run"])}, '
          f'test runs {"labelled" if test else "untouched"}', flush=True)


def summarize(subs, root, out_dir):
    t = pd.concat([pd.read_csv(out_dir / f'events_sub{s:02d}.csv') for s in subs],
                  ignore_index=True)
    t.to_csv(out_dir / 'events_dev.csv', index=False)
    v = t[t['valid'] & t['audit_onset'].notna()].copy()
    v['abs_diff'] = v['label_minus_audit'].abs()
    agg = {'n': ('label_minus_audit', 'size'),
           'median_ms': ('label_minus_audit', lambda s: 1000 * s.median()),
           'q25_ms': ('label_minus_audit', lambda s: 1000 * s.quantile(0.25)),
           'q75_ms': ('label_minus_audit', lambda s: 1000 * s.quantile(0.75)),
           'big_pct': ('abs_diff', lambda s: 100 * (s > BIG_DIFF).mean())}
    per = v.groupby('sub').agg(**agg)
    per_manual = v.groupby(['sub', 'manual']).agg(**agg).unstack('manual')
    per.to_csv(out_dir / 'audit_per_subject.csv')
    per_manual.to_csv(out_dir / 'audit_per_subject_manual.csv')
    v['rt_bin'] = pd.cut(v['rt'], RT_EDGES)
    by_rt = v.groupby(['rt_bin', 'manual'], observed=True).agg(**agg).reset_index()
    by_rt.to_csv(out_dir / 'audit_by_rt.csv', index=False)

    # Trial counts and cup returns.
    counts = t.groupby('sub').agg(n_trials=('trial', 'size'), n_discard=('discard', 'sum'),
                                  n_false_start=('false_start', 'sum'), n_valid=('valid', 'sum'),
                                  n_manual_valid=('manual', lambda s: int((s & t.loc[s.index,
                                                                                     'valid'])
                                                                           .sum())),
                                  n_audit_excluded=('audit_reason', lambda s: int(s.notna().sum())),
                                  n_return_missing=('ret_found', lambda s: int((~s).sum())),
                                  rt_median=('rt', 'median'),
                                  rt_iqr=('rt', lambda s: s.quantile(0.75) - s.quantile(0.25)))
    counts.to_csv(out_dir / 'counts.csv')
    reasons = t['audit_reason'].value_counts(dropna=True)
    with pd.option_context('display.width', 250, 'display.max_columns', 30,
                           'display.float_format', '{:.1f}'.format):
        print(counts.to_string())
        print(per.to_string())
        print(per_manual.to_string())
        print(by_rt.to_string(index=False))
        print(f'pooled: median {1000 * v["label_minus_audit"].median():.0f} ms, '
              f'|diff| > {BIG_DIFF * 1000:.0f} ms {100 * (v["abs_diff"] > BIG_DIFF).mean():.1f}%, '
              f'manual {100 * (v.loc[v.manual, "abs_diff"] > BIG_DIFF).mean():.1f}%, '
              f'automatic {100 * (v.loc[~v.manual, "abs_diff"] > BIG_DIFF).mean():.1f}%')
        print('audit exclusions:', reasons.to_dict())
        print(f'returns found {t["ret_found"].mean():.1%} of {len(t)} trials')
    _plot_examples(v, root, out_dir)
    _plot_hist(v, out_dir)


def _rest_level(j, t_ref):
    b0, b1 = int(round((t_ref - BASE) * FS)), int(round(t_ref * FS))
    if b0 < 0:
        return np.nan
    return j[b0:b1].mean() + BASE_SD * j[b0:b1].std()


def _backward(j, a, i0, i1, thr):
    # First main movement in [i0, i1) on the posture deviation, then back to rest on the jerk.
    if i1 <= i0 or i0 < int(round(BASE * FS)):
        return None, None, 'empty'
    dev = np.linalg.norm(a[i0:i1] - a[i0 - int(round(BASE * FS)):i0].mean(axis=0), axis=1)
    seg = j[i0:i1]
    k   = int(np.flatnonzero(dev >= ANCHOR * dev.max())[0])
    if seg[k] <= thr:
        return None, k, 'not at rest'
    below = np.flatnonzero(seg[:k + 1] < thr)
    if len(below) == 0:
        return None, k, 'moving at start'
    return below[-1] + 1, k, None


def _audit(j, a, tone, end, floor, base_max):
    out = {'audit_onset': np.nan, 'audit_anchor': np.nan, 'audit_threshold': np.nan,
           'audit_reason': None}
    thr = _rest_level(j, tone)
    if np.isnan(thr):
        out['audit_reason'] = 'no baseline'
        return out
    if thr > base_max:
        out['audit_threshold'] = thr
        out['audit_reason']    = 'moving before tone'
        return out
    thr    = max(floor, thr)
    b1, i1 = int(round(tone * FS)), min(int(round(end * FS)), len(j))
    i, k, why = _backward(j, a, b1, i1, thr)
    out['audit_threshold'] = thr
    out['audit_anchor']    = np.nan if k is None else (b1 + k) / FS
    if i is None:
        out['audit_reason'] = {'not at rest': 'not at rest before tone',
                               'moving at start': 'moving at tone'}.get(why, why)
        return out
    out['audit_onset'] = (b1 + i) / FS
    return out


def _return(j, a, end, nxt, floor):
    out = {'ret_found': False, 'ret_start': np.nan, 'ret_end': np.nan}
    if np.isnan(nxt):
        return out
    thr, thr2 = _rest_level(j, end), _rest_level(j, nxt)
    a0, a1 = int(round(end * FS)), int(round((nxt - BASE) * FS))
    if np.isnan(thr) or np.isnan(thr2) or a1 <= a0 + int(round(BASE * FS)):
        return out
    i, k, _ = _backward(j, a, a0, a1, max(floor, thr))
    if i is None:
        return out

    # End: last sample above the rest level before the next tone.
    above = np.flatnonzero(j[a0 + k:a1] >= max(floor, thr2))
    stop  = k + (above[-1] + 1 if len(above) else 0)
    return {'ret_found': True, 'ret_start': (a0 + i) / FS, 'ret_end': (a0 + stop) / FS}


def _plot_examples(v, root, out_dir):
    worst = v.reindex(v['abs_diff'].sort_values(ascending=False).index).head(N_EXAMPLES)
    rng   = np.random.default_rng(0)
    typ   = v.iloc[rng.choice(len(v), N_EXAMPLES, replace=False)]
    fig, axes = plt.subplots(2, N_EXAMPLES, figsize=(2.6 * N_EXAMPLES, 5.2), facecolor=SURFACE)
    cache = {}
    for row, picks in enumerate((typ, worst)):
        for ax, e in zip(axes[row], picks.itertuples()):
            key = (e.sub, e.ses, e.run)
            if key not in cache:
                cache = {key: jerk(lowpass_acc(load_run(root, *key)['acc']['sig'], FS), FS)}
            j = cache[key]
            i0, i1 = int((e.tone - 1) * FS), int(min(e.end, e.tone + 8) * FS)
            ax.plot(np.arange(i0, i1) / FS - e.tone, j[i0:i1], color='0.2', lw=0.8)
            ax.axvline(e.onset - e.tone, color=C_LABEL, lw=1, label='dataset')
            ax.axvline(e.audit_onset - e.tone, color=C_AUDIT, lw=1, ls='--', label='audit')
            ax.axhline(e.audit_threshold, color=INK_2, lw=0.6, ls=':')
            ax.set_title(f'sub-{e.sub:02d} run {e.run} T{e.trial}{" M" if e.manual else ""}',
                         fontsize=7)
            ax.tick_params(labelsize=6)
    axes[0, 0].legend(fontsize=6, frameon=False)
    axes[0, 0].set_ylabel('Random trials', fontsize=8)
    axes[1, 0].set_ylabel('Largest |dataset - audit|', fontsize=8)
    fig.text(0.5, 0.0, 'Time from start tone (s); rate of change of the 10 Hz low-passed '
             'acceleration (jerk magnitude); M = manually corrected onset.',
             ha='center', fontsize=7, color=INK_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out_dir / 'audit_examples.png', dpi=140, facecolor=SURFACE)
    plt.close(fig)


def _plot_hist(v, out_dir):
    fig, ax = plt.subplots(figsize=(6, 3.6), facecolor=SURFACE)
    bins = np.arange(-500, 501, 10)
    for manual, color in ((False, C_AUDIT), (True, C_LABEL)):
        x = 1000 * v.loc[v['manual'] == manual, 'label_minus_audit']
        ax.hist(x.clip(-500, 500), bins=bins, color=color, alpha=0.6,
                label=f'{"manual" if manual else "automatic"} (n={len(x)})')
    ax.set_xlabel('Dataset onset - audit onset (ms, clipped at 500)')
    ax.set_ylabel('Trials')
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / 'audit_hist.png', dpi=150, facecolor=SURFACE)
    plt.close(fig)


def _accel(root, table, sub, r):
    ev  = load_events(table, sub, r.ses, r.mat_run)
    acc = load_run(root, sub, r.ses, r.bids_run)['acc']['sig']
    a   = lowpass_acc(acc, FS)
    return r, ev, jerk(a, FS), a


if __name__ == '__main__':
    main()

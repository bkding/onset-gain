import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from onset_gain.way import load_lifts, load_series, select_test_runs
from onset_gain.onsets import (BK_SEGMENT, onset_bk, onset_extrapolated, wrist_position,
                                 wrist_speed)

# Reaction-time bins as in by_rt_bin.csv.
RT_EDGES = (0.0, 0.3, 0.45, 0.6, 0.8, 1.2, 1.6, 10.0) # s

# Stopping rule groups.
FAST_RT = 0.6 # s, at or below
SLOW_RT = 0.8 # s, above

# Example plots.
N_EXAMPLES = 6
PLOT_WIN   = (-0.5, 1.5) # s around LED
SEED       = 0
INK        = '#0b0b0b'
INK_2      = '#52514e'
SURFACE    = '#fcfcfb'
C_AUDIT    = '#2a78d6'
C_BK       = '#d6402a'
C_EMG      = '#1baf7a'


def main():
    parser = argparse.ArgumentParser(description='Independent hand-start estimate by the '
                                                 'Botzer and Karniel 2009 regression method, '
                                                 'compared with audit and EMG onset.')
    parser.add_argument('data_root', help='folder holding P1, P2, ... subfolders')
    parser.add_argument('onsets_audit', help='onsets_audit.csv from prepare/way/onsets.py')
    parser.add_argument('--participants', default='1,2,3,4,5,6,7,8,9,10,11,12')
    parser.add_argument('--out', default='onset_method_out')
    parser.add_argument('--stage', choices=('estimate', 'summarize'), default='estimate')
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pids  = [int(p) for p in args.participants.split(',')]
    audit = pd.read_csv(args.onsets_audit)
    if args.stage == 'estimate':
        for pid in pids:
            estimate_participant(Path(args.data_root) / f'P{pid}', pid, audit[audit['pid'] == pid],
                                 out_dir)
    else:
        summarize(pids, Path(args.data_root), out_dir)


def estimate_participant(pdir, pid, audit, out_dir):
    if (out_dir / f'onsets_bk_P{pid}.csv').exists():
        print(f'P{pid}: cached')
        return
    test_runs = select_test_runs(load_lifts(pdir, pid))
    runs      = sorted(int(r) for r in audit['run'].unique())
    assert not set(runs) & set(test_runs)
    rows = []
    for run in runs:
        kin   = load_series(pdir, pid, run)['kin']
        fs    = kin['fs']
        pos   = wrist_position(kin)
        speed = wrist_speed(kin)
        for _, e in audit[(audit['run'] == run) & ~audit['excluded']].iterrows():
            i_led    = int(np.floor(fs * e['led'] + 0.5))
            i_anchor = int(round(e['anchor'] * fs))
            rows.append({'pid': pid, 'run': run, 'lift': int(e['lift']), 'block': int(e['block']),
                         'led': e['led'], 'audit': e['onset'], 'emg_onset': e['emg_onset'],
                         'threshold': e['threshold'],
                         **onset_bk(pos, speed, fs, i_led, i_anchor),
                         'onset_extrap': onset_extrapolated(speed, fs, i_led, i_anchor)})
        print(f'P{pid} S{run}: {len(rows)} trials so far', flush=True)
    t = pd.DataFrame(rows)
    t['rt_audit']       = t['audit'] - t['led']
    t['rt_bk']          = t['onset_bk'] - t['led']
    t['bk_minus_audit'] = t['onset_bk'] - t['audit']
    t['emg_minus_bk']    = t['emg_onset'] - t['onset_bk']
    t['emg_minus_audit'] = t['emg_onset'] - t['audit']
    t['bk_global_minus_audit'] = t['onset_bk_global'] - t['audit']
    t['extrap_minus_audit']    = t['onset_extrap'] - t['audit']
    t['emg_minus_extrap']      = t['emg_onset'] - t['onset_extrap']
    t.to_csv(out_dir / f'onsets_bk_P{pid}.csv', index=False)
    print(f'P{pid}: dev series {runs}, test series {test_runs} untouched', flush=True)


def summarize(pids, data_root, out_dir):
    t = pd.concat([pd.read_csv(out_dir / f'onsets_bk_P{p}.csv') for p in pids], ignore_index=True)
    t.to_csv(out_dir / 'onsets_bk.csv', index=False)
    ok = t[t['onset_bk'].notna()].copy()
    ok['rt_mean'] = (ok['rt_audit'] + ok['rt_bk']) / 2
    cols = {'n': ('rt_audit', 'size'),
            'bk_minus_audit_ms': ('bk_minus_audit', lambda s: 1000 * s.median()),
            'bk_minus_audit_iqr_ms': ('bk_minus_audit', lambda s: 1000 * (s.quantile(0.75)
                                                                    - s.quantile(0.25))),
            'emg_minus_bk_ms': ('emg_minus_bk', lambda s: 1000 * s.median()),
            'emg_minus_audit_ms': ('emg_minus_audit', lambda s: 1000 * s.median()),
            'bk_later_pct': ('bk_minus_audit', lambda s: 100 * (s > 0).mean()),
            'bk_before_emg_pct': ('emg_minus_bk', lambda s: 100 * (s > 0).mean()),
            'bk_global_minus_audit_ms': ('bk_global_minus_audit', lambda s: 1000 * s.median()),
            'extrap_minus_audit_ms': ('extrap_minus_audit', lambda s: 1000 * s.median()),
            'emg_minus_extrap_ms': ('emg_minus_extrap', lambda s: 1000 * s.median())}

    # By RT bin: audit RT as in by_rt_bin, and the mean of both RTs as a check.
    tables = []
    for by in ('rt_audit', 'rt_mean'):
        b = ok.assign(rt_bin=pd.cut(ok[by], RT_EDGES)).groupby('rt_bin', observed=True).agg(**cols)
        tables.append(b.reset_index().assign(binned_by=by))
    bins = pd.concat(tables, ignore_index=True)
    bins.to_csv(out_dir / 'by_rt_bin.csv', index=False)

    # Per participant, overall and in the stopping-rule groups.
    per = ok.groupby('pid').agg(**cols)
    for name, mask in (('fast', ok['rt_audit'] <= FAST_RT), ('slow', ok['rt_audit'] > SLOW_RT)):
        g = ok[mask].groupby('pid')['bk_minus_audit']
        per[f'n_{name}'] = g.size()
        per[f'bk_minus_audit_{name}_ms'] = 1000 * g.median()
    per.to_csv(out_dir / 'per_participant.csv')

    # Stopping rule: median BK - audit in fast and slow trials.
    rule = []
    for method in ('bk_minus_audit', 'extrap_minus_audit'):
        for by in ('rt_audit', 'rt_mean', 'rt_bk'):
            for name, mask in (('RT <= 0.6 s', ok[by] <= FAST_RT),
                               ('RT > 0.8 s', ok[by] > SLOW_RT)):
                d = ok.loc[mask, method]
                rule.append({'difference': method, 'binned_by': by, 'group': name, 'n': len(d),
                             'median_ms': 1000 * d.median(),
                             'q25_ms': 1000 * d.quantile(0.25), 'q75_ms': 1000 * d.quantile(0.75),
                             'n_subjects_earlier': int((ok[mask].groupby('pid')[method]
                                                        .median() < 0).sum())})
    rule = pd.DataFrame(rule)
    rule.to_csv(out_dir / 'stopping_rule.csv', index=False)
    fails = t[t['onset_bk'].isna()]
    with pd.option_context('display.width', 250, 'display.max_columns', 30,
                           'display.float_format', '{:.1f}'.format):
        print(f'{len(ok)} trials with a BK onset, {len(fails)} without: '
              f'{fails["bk_reason"].value_counts().to_dict()}')
        print(bins.to_string(index=False))
        print(per.to_string())
        print(rule.to_string(index=False))
    _plot_bins(ok, out_dir)
    _plot_examples(ok, data_root, out_dir)


def _plot_bins(ok, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), facecolor=SURFACE)
    ok = ok.assign(rt_bin=pd.cut(ok['rt_audit'], RT_EDGES))
    labels = [str(c) for c in ok['rt_bin'].cat.categories]
    for ax, (col, title) in zip(axes, (('bk_minus_audit', 'BK onset - audit onset'),
                                       ('emg_minus_bk', 'EMG onset - BK onset'))):
        data = [1000 * g[col].dropna().to_numpy() for _, g in ok.groupby('rt_bin', observed=False)]
        ax.boxplot(data, showfliers=False)
        ax.axhline(0, color=INK_2, lw=0.8)
        ax.set_xticks(range(1, len(labels) + 1), labels, fontsize=7, rotation=30)
        ax.set_xlabel('audit reaction time bin (s)', color=INK_2)
        ax.set_ylabel(f'{title} (ms)', color=INK_2)
        ax.set_facecolor(SURFACE)
    fig.tight_layout()
    fig.savefig(out_dir / 'by_rt_bin.png', dpi=150, facecolor=SURFACE)
    plt.close(fig)


def _plot_examples(ok, data_root, out_dir):
    rng   = np.random.default_rng(SEED)
    picks = []
    for mask in (ok['rt_audit'] <= FAST_RT, ok['rt_audit'] > SLOW_RT):
        g = ok[mask]
        picks.append(g.iloc[rng.choice(len(g), min(N_EXAMPLES, len(g)), replace=False)])
    picks = pd.concat(picks)
    fig, axes = plt.subplots(2, N_EXAMPLES, figsize=(3 * N_EXAMPLES, 5.6), facecolor=SURFACE)
    cache = {}
    for ax, (_, e) in zip(axes.flat, picks.iterrows()):
        key = (int(e['pid']), int(e['run']))
        if key not in cache:
            kin = load_series(data_root / f'P{key[0]}', *key)['kin']
            cache = {key: (wrist_speed(kin), kin['fs'])}
        speed, fs = cache[key]
        i0, i1 = (int(round((e['led'] + w) * fs)) for w in PLOT_WIN)
        tt = np.arange(i0, i1) / fs - e['led']
        ax.plot(tt, speed[i0:i1], color=INK, lw=0.9)
        for x, color, name in ((e['audit'], C_AUDIT, 'audit'), (e['onset_bk'], C_BK, 'BK'),
                               (e['emg_onset'], C_EMG, 'EMG')):
            ax.axvline(x - e['led'], color=color, lw=1, label=name)
        ax.set_title(f'P{key[0]} S{key[1]} L{int(e["lift"])}, RT {e["rt_audit"]:.2f} s', fontsize=8)
        ax.set_xlim(*PLOT_WIN)
        ax.tick_params(labelsize=7)
        ax.set_facecolor(SURFACE)
    axes[0, 0].legend(fontsize=7, frameon=False)
    axes[0, 0].set_ylabel('Wrist speed, audit RT <= 0.6 s', fontsize=8)
    axes[1, 0].set_ylabel('Wrist speed, audit RT > 0.8 s', fontsize=8)
    fig.text(0.5, 0.0, f'Time from LED (s). BK: static mean and one-parameter cubic, '
             f'{BK_SEGMENT * 1000:.0f} ms segments, search up to 20% of peak speed, '
             f'latest local minimum.',
             ha='center', fontsize=8, color=INK_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out_dir / 'examples.png', dpi=150, facecolor=SURFACE)
    plt.close(fig)


if __name__ == '__main__':
    main()

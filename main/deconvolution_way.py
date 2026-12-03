import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.signal

from reach_or_cue.way import WARMUP, mat_field, load_lifts, load_mat, load_series, select_test_runs
from reach_or_cue.deconvolution import (CHANNELS, EEG_FS, EXCL_SPAN, FIR, KERNEL_BASE, MAIN,
                                        SCORE_FS, SIM_PASS, SIM_R2, center, collinearity, condition,
                                        design, fir_lags, kernels, logit, prepare, shares,
                                        simulate_scores, split_row, split_shares)
from reach_or_cue.features import F_MRCP, causal_filter, channel_index
from reach_or_cue.ica import clean, load_cleaner
from reach_or_cue.online import sign_flip_p

# LED onset reference.
LED_ONSET = 1.0 # s, indicator length after LED on

# Random seed.
SEED = 0

# Signals in summaries: key, label.
SUMMARY = (('eeg_score', 'EEG detector score'),
           ('emg_score', 'EMG detector score (positive control)'),
           ('led', 'LED on/off (negative control)'),
           ('led_onset', 'LED first 1 s (cue-locked control)'), ('central', 'EEG Cz, C3, C4'),
           ('occipital', 'EEG O1, Oz, O2'))

# Colors.
INK     = '#0b0b0b'
INK_2   = '#52514e'
GRID    = '#e4e3df'
SURFACE = '#fcfcfb'
C_LED   = '#d6402a'
C_HAND  = '#2a78d6'


def main():
    parser = argparse.ArgumentParser(description='Regression deconvolution of detector scores and '
                                                 'EEG into LED-locked and hand-start-locked parts '
                                                 'on WAY-EEG-GAL dev series.')
    parser.add_argument('data_root', help='folder holding P1, P2, ... subfolders')
    parser.add_argument('scores_dir', help='folder holding scores_P#.npz from pseudo_online_way.py')
    parser.add_argument('--participants', default='1,2,3,4,5,6,7,8,9,10,11,12')
    parser.add_argument('--out', default='deconvolution_out')
    parser.add_argument('--stage', choices=('fit', 'summarize'), default='fit')
    parser.add_argument('--labels', choices=('dataset', 'audit'), default='dataset')
    parser.add_argument('--split-onset', action='store_true',
                        help='also drop the pre- and post-onset parts of the hand-start kernel')
    parser.add_argument('--ica', help='folder holding fold-wise cleaner_<pid>_<run>.npz')
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pids = [int(p) for p in args.participants.split(',')]
    if args.stage == 'fit':
        for pid in pids:
            fit_participant(Path(args.data_root) / f'P{pid}', pid, Path(args.scores_dir), out_dir,
                            args.labels, args.split_onset, args.ica)
    else:
        summarize(pids, out_dir)
        if args.split_onset:
            summarize_split(pids, out_dir)


def fit_participant(pdir, pid, scores_dir, out_dir, labels, split=False, ica=None):
    if (out_dir / f'shares_P{pid}.csv').exists():
        print(f'P{pid}: cached')
        return
    rng       = np.random.default_rng(SEED + pid)
    events    = _events(pdir, pid, labels)
    test_runs = select_test_runs(load_lifts(pdir, pid))
    scores    = np.load(scores_dir / f'scores_P{pid}.npz')
    runs      = sorted(int(k.split('|')[1]) for k in scores.files if k.startswith('t|'))
    assert not set(runs) & set(test_runs)

    # Scores and LED state on the 20 Hz grid.
    prep_s, ys_s, prep_e, ys_e, blocks, keep = {}, {}, {}, {}, {}, {}
    for run in runs:
        ev = events[events['run'] == run]
        t  = scores[f't|{run}']
        keep[run] = _keep(t, ev)
        X, blocks['score'] = design(len(t), SCORE_FS, t[0], ev)
        prep_s[run] = prepare(X[keep[run]])
        on    = ev[['led_on', 'led_off']].to_numpy()
        lit   = ((t[:, None] >= on[:, 0]) & (t[:, None] < on[:, 1])).any(axis=1)
        onset = ((t[:, None] >= on[:, 0]) & (t[:, None] < on[:, 0] + LED_ONSET)).any(axis=1)
        ys_s[run] = center(np.column_stack([logit(scores[f'EEG|{run}']),
                                            logit(scores[f'EMG|{run}']),
                                            lit.astype(float), onset.astype(float)])[keep[run]])

        # EEG channels on the 50 Hz grid.
        eeg = load_series(pdir, pid, run)['eeg']
        if ica is not None:
            eeg = clean(eeg, load_cleaner(ica, pid, run))
        eeg, t_e = _eeg_channels(eeg)
        keep_e   = _keep(t_e, ev)
        X, blocks['eeg'] = design(len(t_e), EEG_FS, t_e[0], ev)
        prep_e[run] = prepare(X[keep_e])
        ys_e[run] = center(eeg[keep_e])
    names_s = ['eeg_score', 'emg_score', 'led', 'led_onset']
    names_e = [c for group in CHANNELS.values() for c in group]

    # Unique held-out variance of each main regressor.
    rows = []
    for prep, ys, block, names in ((prep_s, ys_s, blocks['score'], names_s),
                                   (prep_e, ys_e, blocks['eeg'], names_e)):
        r2 = shares(prep, ys, block)
        for j, name in enumerate(names):
            rows.append({'pid': pid, 'signal': name, 'r2_full': r2['full'][j],
                         'd_led': r2['full'][j] - r2['no_led'][j],
                         'd_hand': r2['full'][j] - r2['no_hand_start'][j],
                         'd_main': r2['full'][j] - r2['no_main'][j]})
    pd.DataFrame(rows).to_csv(out_dir / f'shares_P{pid}.csv', index=False)

    # Pre- and post-onset parts of the hand-start kernel, and design conditioning.
    if split:
        split_rows, cond_rows = [], []
        for prep, ys, block, names, fs, tag in ((prep_s, ys_s, blocks['score'], names_s, SCORE_FS,
                                                 'score'),
                                                (prep_e, ys_e, blocks['eeg'], names_e, EEG_FS,
                                                 'eeg')):
            r2 = {**shares(prep, ys, block), **split_shares(prep, ys, block, fs)}
            for j, name in enumerate(names):
                split_rows.append(split_row(pid, name, r2, j))
            cond_rows.append({'pid': pid, 'design': tag, **condition(prep)})
        pd.DataFrame(split_rows).to_csv(out_dir / f'shares_split_P{pid}.csv', index=False)
        pd.DataFrame(cond_rows).to_csv(out_dir / f'design_P{pid}.csv', index=False)

    # Kernels on all dev series.
    arrays = {}
    for prep, ys, block, names, fs in ((prep_s, ys_s, blocks['score'], names_s, SCORE_FS),
                                       (prep_e, ys_e, blocks['eeg'], names_e, EEG_FS)):
        beta = kernels(prep, ys)
        for name in MAIN:
            arrays[f'lag|{name}|{fs:g}'] = fir_lags(FIR[name], fs) / fs
            for j, sig in enumerate(names):
                arrays[f'{sig}|{name}'] = beta[block[name], j]
    np.savez_compressed(out_dir / f'kernels_P{pid}.npz', **arrays)

    # Identifiability: collinearity and simulated scores.
    ev_dev = events[events['run'].isin(runs)]
    rt     = (ev_dev['hand_start'] - ev_dev['led_on']).to_numpy()
    b      = blocks['score']
    ident  = {'pid': pid, 'n_trials': len(ev_dev), 'rt_median': np.median(rt),
              'rt_iqr': np.subtract(*np.percentile(rt, [75, 25])),
              'led_from_hand_r2': collinearity(prep_s, b['led'], b['hand_start']),
              'hand_from_led_r2': collinearity(prep_s, b['hand_start'], b['led'])}
    ident['sim_signal_r2'] = max(rows[0]['r2_full'], SIM_R2)
    ident['n_excluded'] = int(ev_dev['excluded'].sum())
    sim_rows = simulate_scores(rng, pid, prep_s, ys_s, scores, events, runs, b,
                               ident['sim_signal_r2'], keep, split)
    sim = pd.DataFrame(sim_rows)
    if split:
        sim.to_csv(out_dir / f'simulation_split_P{pid}.csv', index=False)
        sim = sim[['pid', 'kind', 'rep', 'r2_full', 'd_led', 'd_hand']]
    for kind, g in sim.groupby('kind'):
        right = g['d_led'] > g['d_hand'] if kind == 'cue-locked' else g['d_hand'] > g['d_led']
        ident[f'sim_{kind}_correct'] = float(right.mean())
    ident['identifiable'] = bool(ident['sim_cue-locked_correct'] >= SIM_PASS and
                                 ident['sim_movement-locked_correct'] >= SIM_PASS)
    sim.to_csv(out_dir / f'simulation_P{pid}.csv', index=False)
    pd.DataFrame([ident]).to_csv(out_dir / f'identifiability_P{pid}.csv', index=False)
    print(f'P{pid}: runs {runs}, test series {test_runs} untouched, identifiable '
          f'{ident["identifiable"]}', flush=True)


def summarize(pids, out_dir):
    sh    = pd.concat([pd.read_csv(out_dir / f'shares_P{p}.csv') for p in pids], ignore_index=True)
    ident = pd.concat([pd.read_csv(out_dir / f'identifiability_P{p}.csv') for p in pids],
                      ignore_index=True)
    sim   = pd.concat([pd.read_csv(out_dir / f'simulation_P{p}.csv') for p in pids],
                      ignore_index=True)

    # Channel groups as means over channels.
    groups = [sh[sh['signal'].isin(chs)].groupby('pid')[['r2_full', 'd_led', 'd_hand', 'd_main']]
              .mean()
              .assign(signal=name).reset_index() for name, chs in CHANNELS.items()]
    sh = pd.concat([sh] + groups, ignore_index=True)
    sh['led_share'] = sh['d_led'] / (sh['d_led'] + sh['d_hand'])
    sh['d_shared']  = sh['d_main'] - sh['d_led'] - sh['d_hand']
    sh = sh.merge(ident[['pid', 'identifiable']], on='pid')
    sh.to_csv(out_dir / 'shares.csv', index=False)
    ident.to_csv(out_dir / 'identifiability.csv', index=False)
    sim_sum = (sim.groupby(['pid', 'kind'])[['d_led', 'd_hand']].mean().reset_index())
    sim_sum.to_csv(out_dir / 'simulation.csv', index=False)

    # Sign-flip tests across participants.
    tests = []
    for key, _ in SUMMARY:
        g_all = sh[sh['signal'] == key]
        for subset, g in (('identifiable', g_all[g_all['identifiable']]), ('all', g_all)):
            for name, d in (('d_hand - d_led', g['d_hand'] - g['d_led']), ('d_led', g['d_led']),
                            ('d_hand', g['d_hand'])):
                d = d.to_numpy()
                tests.append({'signal': key, 'subset': subset, 'quantity': name, 'n': len(d),
                              'mean': d.mean(), 'n_positive': int((d > 0).sum()),
                              'p_two_sided': sign_flip_p(d)})
    tests = pd.DataFrame(tests)
    tests.to_csv(out_dir / 'tests.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 30,
                           'display.float_format', '{:.4f}'.format):
        print(ident.to_string(index=False))
        print(sh[sh['signal'].isin([k for k, _ in SUMMARY])]
              .pivot(index='pid', columns='signal', values=['d_led', 'd_hand']).to_string())
        print(tests.to_string(index=False))
    _plot_kernels(pids, ident, out_dir)
    _plot_shares(sh, ident, sim_sum, out_dir)


def summarize_split(pids, out_dir):
    sh    = pd.concat([pd.read_csv(out_dir / f'shares_split_P{p}.csv') for p in pids],
                      ignore_index=True)
    ident = pd.read_csv(out_dir / 'identifiability.csv')
    cond  = pd.concat([pd.read_csv(out_dir / f'design_P{p}.csv') for p in pids], ignore_index=True)
    sim   = pd.concat([pd.read_csv(out_dir / f'simulation_split_P{p}.csv') for p in pids],
                      ignore_index=True)

    # Channel groups as means over channels.
    value_cols = ['r2_full', 'd_led', 'd_hand', 'd_hand_pre', 'd_hand_post', 'd_main', 'd_shared']
    groups = [sh[sh['signal'].isin(chs)].groupby('pid')[value_cols].mean()
              .assign(signal=name).reset_index() for name, chs in CHANNELS.items()]
    sh = pd.concat([sh] + groups, ignore_index=True).merge(ident[['pid', 'identifiable']], on='pid')
    sh['led_minus_pre'] = sh['d_led'] - sh['d_hand_pre']
    sh.to_csv(out_dir / 'shares_split.csv', index=False)
    cond.to_csv(out_dir / 'design_condition.csv', index=False)
    sim_sum = (sim.groupby(['pid', 'kind'])[['d_led', 'd_hand', 'd_hand_pre', 'd_hand_post']]
                  .mean().reset_index())
    sim_sum.to_csv(out_dir / 'simulation_split.csv', index=False)

    # Sign-flip tests: main (LED, pre-onset, difference), secondary (post, unsplit, shared).
    tests = []
    for key, _ in SUMMARY:
        g_all = sh[sh['signal'] == key]
        for subset, g in (('identifiable', g_all[g_all['identifiable']]), ('all', g_all)):
            for name, role in (('d_led', 'main'), ('d_hand_pre', 'main'),
                               ('led_minus_pre', 'main'), ('d_hand_post', 'secondary'),
                               ('d_hand', 'secondary'), ('d_shared', 'secondary')):
                d = g[name].to_numpy()
                tests.append({'signal': key, 'subset': subset, 'quantity': name, 'role': role,
                              'n': len(d), 'mean': d.mean(), 'n_positive': int((d > 0).sum()),
                              'p_two_sided': sign_flip_p(d)})
    tests = pd.DataFrame(tests)
    tests.to_csv(out_dir / 'tests_split.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 30,
                           'display.float_format', '{:.4f}'.format):
        print(cond.to_string(index=False))
        print(sh[sh['signal'].isin([k for k, _ in SUMMARY])]
              .pivot(index='pid', columns='signal', values=['d_led', 'd_hand_pre', 'd_hand_post'])
              .to_string())
        print(tests.to_string(index=False))
        print(sim_sum.groupby('kind')[['d_led', 'd_hand_pre', 'd_hand_post']].mean().to_string())
    _plot_kernels(pids, ident, out_dir, baseline=True)


def _events(pdir, pid, labels='dataset'):
    p     = mat_field(load_mat(pdir / f'P{pid}_AllLifts.mat'), 'P')
    col   = {str(c): i for i, c in enumerate(np.atleast_1d(mat_field(p, 'ColNames')))}
    lifts = np.asarray(mat_field(p, 'AllLifts'), dtype=float)

    # Event times on the series clock.
    t0 = lifts[:, col['StartTime']] - lifts[:, col['LEDOn']]
    ev = pd.DataFrame({'run':        lifts[:, col['Run']].astype(int),
                       'lift':       lifts[:, col['Lift']].astype(int),
                       'led':        t0 + lifts[:, col['LEDOn']],
                       'led_on':     t0 + lifts[:, col['LEDOn']],
                       'led_off':    t0 + lifts[:, col['LEDOff']],
                       'hand_start': t0 + lifts[:, col['tHandStart']],
                       'lift_off':   t0 + lifts[:, col['tLiftOff']],
                       'replace':    t0 + lifts[:, col['tReplace']],
                       'hand_stop':  t0 + lifts[:, col['tHandStop']]})

    # Audit hand start; excluded trials keep the dataset time and are masked.
    ev['excluded'] = False
    if labels == 'audit':
        audit = pd.read_csv(pdir / f'P{pid}_onsets_audit.csv')
        ev = ev.merge(audit, on=['run', 'lift'], how='left')
        ev['excluded']   = ev['onset'].isna() & ev['run'].isin(audit['run'].unique())
        ev['hand_start'] = ev['onset'].fillna(ev['hand_start'])
        ev = ev.drop(columns='onset')
    return ev


def _keep(t, ev):
    keep = np.ones(len(t), bool)
    for _, e in ev[ev['excluded']].iterrows():
        keep &= ~((t >= e['led_on'] + EXCL_SPAN[0]) & (t < e['hand_stop'] + EXCL_SPAN[1]))
    return keep


def _eeg_channels(eeg):
    fs  = eeg['fs']
    car = eeg['sig'] - eeg['sig'].mean(axis=1, keepdims=True)
    idx = channel_index(eeg['names'], [c for group in CHANNELS.values() for c in group])
    sos = scipy.signal.butter(2, F_MRCP, btype='bandpass', fs=fs, output='sos')
    x   = causal_filter(sos, car[:, idx])
    step  = int(round(fs / EEG_FS))
    first = int(round(WARMUP * fs))
    keep  = np.arange(first, len(x), step)
    return x[keep], keep / fs


def _plot_kernels(pids, ident, out_dir, baseline=False):
    ok   = dict(zip(ident['pid'], ident['identifiable']))
    rows = (('eeg_score', 'EEG score (logit)', SCORE_FS),
            ('emg_score', 'EMG score (logit)', SCORE_FS),
            ('led', 'LED on/off', SCORE_FS), ('Cz', 'EEG Cz (µV)', EEG_FS),
            ('Oz', 'EEG Oz (µV)', EEG_FS))
    fig, axes = plt.subplots(len(rows), 2, figsize=(9, 2.1 * len(rows)), facecolor=SURFACE,
                             sharex='col')
    for r, (sig, label, fs) in enumerate(rows):
        for c, (name, color, title) in enumerate((('led', C_LED, 'LED-locked kernel'),
                                                  ('hand_start', C_HAND,
                                                   'Hand-start-locked kernel'))):
            ax = axes[r, c]
            ax.set_facecolor(SURFACE)
            stack = []
            for pid in pids:
                k   = np.load(out_dir / f'kernels_P{pid}.npz')
                lag = k[f'lag|{name}|{fs:g}']
                y   = k[f'{sig}|{name}']
                if baseline:
                    y = y - y[lag < lag[0] + KERNEL_BASE].mean()
                stack.append(y)
                ax.plot(lag, y, color=color if ok[pid] else '0.6', lw=0.7, alpha=0.6,
                        ls='-' if ok[pid] else '--')
            ax.plot(lag, np.mean(stack, axis=0), color=INK, lw=2)
            ax.axvline(0, color=INK_2, lw=0.8)
            ax.axhline(0, color=GRID, lw=0.8)
            if r == 0:
                ax.set_title(title, color=INK, fontsize=10, loc='left')
            if c == 0:
                ax.set_ylabel(label, color=INK_2, fontsize=8.5)
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
            ax.tick_params(colors=INK_2, labelsize=8)
    axes[-1, 0].set_xlabel('Time from LED on (s)', color=INK_2)
    axes[-1, 1].set_xlabel('Time from hand start (s)', color=INK_2)
    note = (f' Each kernel minus its mean over the first {KERNEL_BASE:g} s (display only).'
            if baseline else '')
    fig.text(0.5, -0.01, 'Thin lines: participants (dashed grey = not identifiable in simulation); '
             'black: mean. Fitted jointly with lift-off, replace and hand-stop kernels on all dev '
             'series.' + note, ha='center', color=INK_2, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out_dir / ('kernels_baseline.png' if baseline else 'kernels.png'), dpi=170,
                bbox_inches='tight', facecolor=SURFACE)
    plt.close(fig)


def _plot_shares(sh, ident, sim_sum, out_dir):
    fig, axes = plt.subplots(1, len(SUMMARY) + 1, figsize=(19, 3.6), facecolor=SURFACE)
    pids = sorted(ident['pid'])
    x    = np.arange(len(pids))
    ok   = dict(zip(ident['pid'], ident['identifiable']))
    for ax, (key, title) in zip(axes, SUMMARY):
        g = sh[sh['signal'] == key].set_index('pid').loc[pids]
        ax.bar(x - 0.2, 100 * g['d_led'], 0.4, color=C_LED, label='LED regressors removed')
        ax.bar(x + 0.2, 100 * g['d_hand'], 0.4, color=C_HAND, label='Hand-start regressors removed')
        _decorate(ax, title, pids, ok)
    axes[0].set_ylabel('Drop in held-out R² (% of variance)', color=INK_2, fontsize=8.5)
    axes[0].legend(fontsize=7, frameon=False)

    # Simulated streams.
    ax = axes[-1]
    for kind, color, dx in (('cue-locked', C_LED, -0.2), ('movement-locked', C_HAND, 0.2)):
        g = sim_sum[sim_sum['kind'] == kind].set_index('pid').loc[pids]
        ax.bar(x + dx, 100 * (g['d_hand'] - g['d_led']), 0.4, color=color,
               label=f'simulated {kind}')
    _decorate(ax, 'Simulation: hand minus LED drop', pids, ok)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / 'shares.png', dpi=150, bbox_inches='tight', facecolor=SURFACE)
    plt.close(fig)


def _decorate(ax, title, pids, ok):
    ax.set_facecolor(SURFACE)
    ax.axhline(0, color=INK_2, lw=0.8)
    ax.set_xticks(range(len(pids)), [f'P{p}' if ok[p] else f'(P{p})' for p in pids],
                  fontsize=7, rotation=90, color=INK)
    ax.set_title(title, color=INK, fontsize=9, loc='left')
    ax.grid(axis='y', color=GRID, lw=0.8)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK_2, length=0, labelsize=7)


if __name__ == '__main__':
    main()

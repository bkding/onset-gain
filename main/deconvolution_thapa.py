import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.signal

from reach_or_cue.deconvolution import (CHANNELS, EEG_FS, EXCL_SPAN, FIR, KERNEL_BASE, MAIN,
                                        SCORE_FS, SIM_PASS, SIM_R2, center, collinearity, condition,
                                        design, fir_lags, kernels, logit, prepare, shares,
                                        simulate_scores, split_row, split_shares)
from reach_or_cue.features import F_MRCP, causal_filter, channel_index
from reach_or_cue.ica import clean, load_cleaner
from reach_or_cue.online import sign_flip_p
from reach_or_cue.thapa import CUE_ONSET, WARMUP, load_run

# FIR windows: start tone, onset, and nuisance events (s).
FIR_T = {'led': FIR['led'], 'hand_start': FIR['hand_start'], 'end': (-0.5, 1.0),
         'ret_start': (-0.5, 1.0)}

# Signals.
SIGNALS = ('eeg_score', 'eog_score', 'cue_onset', 'central', 'occipital')

# Random seed.
SEED = 0


def main():
    parser = argparse.ArgumentParser(description='Thapa dev runs: regression deconvolution of '
                                                 'detector scores and EEG into start-tone-locked '
                                                 'and onset-locked parts.')
    parser.add_argument('data_root', help='extracted BIDS folder')
    parser.add_argument('online_dir', help='folder holding scores_P#.npz and lifts_P#.csv')
    parser.add_argument('--subjects', default=','.join(str(s) for s in range(1, 24)))
    parser.add_argument('--out', default='thapa_deconvolution_out')
    parser.add_argument('--stage', choices=('fit', 'summarize'), default='fit')
    parser.add_argument('--way', help='WAY shares_split.csv for the side-by-side table')
    parser.add_argument('--ica', help='folder holding fold-wise cleaner_<sub>_<run>.npz')
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    subs = [int(s) for s in args.subjects.split(',')]
    if args.stage == 'fit':
        for sub in subs:
            fit_subject(Path(args.data_root), Path(args.online_dir), sub, out_dir, args.ica)
    else:
        summarize(subs, out_dir, args.way)


def fit_subject(root, online, sub, out_dir, ica=None):
    if (out_dir / f'shares_split_P{sub}.csv').exists():
        print(f'sub-{sub:02d}: cached')
        return
    rng    = np.random.default_rng(SEED + sub)
    scores = np.load(online / f'scores_P{sub}.npz')
    lifts  = pd.read_csv(online / f'lifts_P{sub}.csv')
    runs   = sorted(int(k.split('|')[1]) for k in scores.files if k.startswith('t|'))

    prep_s, ys_s, prep_e, ys_e, blocks, keep, sim_ev = {}, {}, {}, {}, {}, {}, []
    for run in runs:
        ev  = lifts[lifts['run'] == run]
        evd = _events(ev)
        t   = scores[f't|{run}']
        keep[run] = _keep(t, ev)
        X, blocks['score'] = design(len(t), SCORE_FS, t[0], evd, FIR_T)
        prep_s[run] = prepare(X[keep[run]])
        cue = ((t[:, None] >= ev['tone'].to_numpy()) &
               (t[:, None] < ev['tone'].to_numpy() + CUE_ONSET)).any(axis=1)
        ys_s[run] = center(np.column_stack([logit(scores[f'EEG|{run}']),
                                            logit(scores[f'EOG|{run}']),
                                            cue.astype(float)])[keep[run]])

        # EEG channels, average reference, on the 50 Hz grid.
        ses = int(ev['ses'].iloc[0])
        d   = load_run(root, sub, ses, run)
        eeg = d['eeg'] if ica is None else clean(d['eeg'], load_cleaner(ica, sub, run), d['eog'])
        eeg, t_e = _eeg_channels(eeg)
        keep_e   = _keep(t_e, ev)
        X, blocks['eeg'] = design(len(t_e), EEG_FS, t_e[0], evd, FIR_T)
        prep_e[run] = prepare(X[keep_e])
        ys_e[run]   = center(eeg[keep_e])
        sim_ev.append(ev[ev['hand_start'].notna()])
    names_s = ['eeg_score', 'eog_score', 'cue_onset']
    names_e = [c for group in CHANNELS.values() for c in group]

    # Unique held-out variance, split hand block, conditioning, kernels.
    rows, cond_rows, arrays = [], [], {}
    for prep, ys, block, names, fs, tag in ((prep_s, ys_s, blocks['score'], names_s, SCORE_FS,
                                             'score'),
                                            (prep_e, ys_e, blocks['eeg'], names_e, EEG_FS,
                                             'eeg')):
        r2 = {**shares(prep, ys, block), **split_shares(prep, ys, block, fs)}
        rows += [split_row(sub, name, r2, j) for j, name in enumerate(names)]
        cond_rows.append({'pid': sub, 'design': tag, **condition(prep)})
        beta = kernels(prep, ys)
        for name in MAIN:
            arrays[f'lag|{name}|{fs:g}'] = fir_lags(FIR_T[name], fs) / fs
            for j, sig in enumerate(names):
                arrays[f'{sig}|{name}'] = beta[block[name], j]
    pd.DataFrame(rows).to_csv(out_dir / f'shares_split_P{sub}.csv', index=False)
    pd.DataFrame(cond_rows).to_csv(out_dir / f'design_P{sub}.csv', index=False)
    np.savez_compressed(out_dir / f'kernels_P{sub}.npz', **arrays)

    # Identifiability: collinearity and simulated scores, rule as on WAY.
    sim_ev = pd.concat(sim_ev, ignore_index=True)
    rt     = (sim_ev['hand_start'] - sim_ev['led_on']).to_numpy()
    b      = blocks['score']
    ident  = {'pid': sub, 'n_trials': len(sim_ev), 'rt_median': np.median(rt),
              'rt_iqr': np.subtract(*np.percentile(rt, [75, 25])),
              'led_from_hand_r2': collinearity(prep_s, b['led'], b['hand_start']),
              'hand_from_led_r2': collinearity(prep_s, b['hand_start'], b['led']),
              'sim_signal_r2': max(rows[0]['r2_full'], SIM_R2)}
    sim = pd.DataFrame(simulate_scores(rng, sub, prep_s, ys_s, scores, sim_ev, runs, b,
                                       ident['sim_signal_r2'], keep, True))
    for kind, g in sim.groupby('kind'):
        right = g['d_led'] > g['d_hand'] if kind == 'cue-locked' else g['d_hand'] > g['d_led']
        ident[f'sim_{kind}_correct'] = float(right.mean())
    ident['identifiable'] = bool(ident['sim_cue-locked_correct'] >= SIM_PASS and
                                 ident['sim_movement-locked_correct'] >= SIM_PASS)
    sim.to_csv(out_dir / f'simulation_P{sub}.csv', index=False)
    pd.DataFrame([ident]).to_csv(out_dir / f'identifiability_P{sub}.csv', index=False)
    print(f'sub-{sub:02d}: runs {runs}, identifiable {ident["identifiable"]}', flush=True)


def summarize(subs, out_dir, way):
    sh    = pd.concat([pd.read_csv(out_dir / f'shares_split_P{s}.csv') for s in subs],
                      ignore_index=True)
    ident = pd.concat([pd.read_csv(out_dir / f'identifiability_P{s}.csv') for s in subs],
                      ignore_index=True)
    cond  = pd.concat([pd.read_csv(out_dir / f'design_P{s}.csv') for s in subs],
                      ignore_index=True)
    sim   = pd.concat([pd.read_csv(out_dir / f'simulation_P{s}.csv') for s in subs],
                      ignore_index=True)
    value_cols = ['r2_full', 'd_led', 'd_hand', 'd_hand_pre', 'd_hand_post', 'd_main', 'd_shared']
    groups = [sh[sh['signal'].isin(chs)].groupby('pid')[value_cols].mean()
              .assign(signal=name).reset_index() for name, chs in CHANNELS.items()]
    sh = pd.concat([sh] + groups, ignore_index=True).merge(ident[['pid', 'identifiable']], on='pid')
    sh['led_minus_pre'] = sh['d_led'] - sh['d_hand_pre']
    sh.to_csv(out_dir / 'shares_split.csv', index=False)
    ident.to_csv(out_dir / 'identifiability.csv', index=False)
    cond.to_csv(out_dir / 'design_condition.csv', index=False)
    sim_sum = (sim.groupby(['pid', 'kind'])[['d_led', 'd_hand', 'd_hand_pre', 'd_hand_post']]
                  .mean().reset_index())
    sim_sum.to_csv(out_dir / 'simulation.csv', index=False)

    tests = []
    for key in SIGNALS:
        g_all = sh[sh['signal'] == key]
        for subset, g in (('identifiable', g_all[g_all['identifiable']]), ('all', g_all)):
            for name, role in (('d_led', 'main'), ('d_hand_pre', 'main'),
                               ('led_minus_pre', 'main'), ('d_hand_post', 'secondary'),
                               ('d_hand', 'secondary'), ('d_shared', 'secondary')):
                d = g[name].to_numpy()
                tests.append({'signal': key, 'subset': subset, 'quantity': name, 'role': role,
                              'n': len(d), 'mean': d.mean(), 'n_positive': int((d > 0).sum()),
                              'p_two_sided': _flip_p(d)})
    tests = pd.DataFrame(tests)
    tests.to_csv(out_dir / 'tests_split.csv', index=False)

    # Identifiability side by side with WAY.
    comp = ident[['pid', 'rt_iqr', 'led_from_hand_r2', 'hand_from_led_r2',
                  'sim_cue-locked_correct', 'sim_movement-locked_correct', 'identifiable']]
    with pd.option_context('display.width', 250, 'display.max_columns', 30,
                           'display.float_format', '{:.4f}'.format):
        print(comp.to_string(index=False))
        print(cond.groupby('design')['cond'].describe().to_string())
        print(sh[sh['signal'].isin(SIGNALS)]
              .pivot(index='pid', columns='signal', values=['d_led', 'd_hand_pre']).to_string())
        print(tests.to_string(index=False))
        print(sim_sum.groupby('kind')[['d_led', 'd_hand_pre', 'd_hand_post']].mean().to_string())
        if way:
            w = pd.read_csv(Path(way).parent / 'identifiability.csv')
            print('WAY rt_iqr median', w['rt_iqr'].median(), 'led_from_hand_r2 median',
                  w['led_from_hand_r2'].median(), 'identifiable', int(w['identifiable'].sum()))
    _plot_kernels(subs, ident, out_dir)


def _events(ev):
    use = ev['hand_start'].notna()
    return {'led': ev['tone'].to_numpy(), 'hand_start': ev.loc[use, 'hand_start'].to_numpy(),
            'end': ev['end'].to_numpy(), 'ret_start': ev['ret_start'].dropna().to_numpy()}


def _keep(t, ev):
    keep = np.ones(len(t), bool)
    for e in ev[ev['hand_start'].isna()].itertuples():
        keep &= ~((t >= e.tone + EXCL_SPAN[0]) & (t < e.end + EXCL_SPAN[1]))
    return keep


def _eeg_channels(eeg):
    fs  = eeg['fs']
    idx = channel_index(eeg['names'], [c for group in CHANNELS.values() for c in group])
    sos = scipy.signal.butter(2, F_MRCP, btype='bandpass', fs=fs, output='sos')
    x   = causal_filter(sos, eeg['sig'][:, idx])
    step  = int(round(fs / EEG_FS))
    first = int(round(WARMUP * fs))
    keep  = np.arange(first, len(x), step)
    return x[keep], keep / fs


def _flip_p(d, n=200000, seed=0):
    if len(d) <= 16:
        return sign_flip_p(d)
    rng   = np.random.default_rng(seed)
    signs = rng.choice((-1, 1), size=(n, len(d)))
    return float(np.mean(np.abs((signs * d).mean(axis=1)) >= abs(d.mean()) - 1e-12))


def _plot_kernels(subs, ident, out_dir):
    ok   = dict(zip(ident['pid'], ident['identifiable']))
    rows = (('eeg_score', 'EEG score (logit)', SCORE_FS),
            ('eog_score', 'EOG score (logit)', SCORE_FS),
            ('Cz', 'EEG Cz (µV)', EEG_FS), ('Oz', 'EEG Oz (µV)', EEG_FS))
    fig, axes = plt.subplots(len(rows), 2, figsize=(9, 2.1 * len(rows)), sharex='col')
    for r, (sig, label, fs) in enumerate(rows):
        for c, (name, color, title) in enumerate((('led', '#d6402a', 'Start-tone-locked kernel'),
                                                  ('hand_start', '#2a78d6',
                                                   'Onset-locked kernel'))):
            ax, stack = axes[r, c], []
            for sub in subs:
                k   = np.load(out_dir / f'kernels_P{sub}.npz')
                lag = k[f'lag|{name}|{fs:g}']
                y   = k[f'{sig}|{name}']
                y   = y - y[lag < lag[0] + KERNEL_BASE].mean()
                stack.append(y)
                ax.plot(lag, y, color=color if ok[sub] else '0.6', lw=0.6, alpha=0.5)
            ax.plot(lag, np.mean(stack, axis=0), color='k', lw=2)
            ax.axvline(0, color='0.4', lw=0.8)
            if r == 0:
                ax.set_title(title, fontsize=10, loc='left')
            if c == 0:
                ax.set_ylabel(label, fontsize=8.5)
    axes[-1, 0].set_xlabel('Time from start tone (s)')
    axes[-1, 1].set_xlabel('Time from onset (s)')
    fig.text(0.5, -0.01, f'Each kernel minus its mean over the first {KERNEL_BASE:g} s (display '
             f'only); grey = not identifiable; black = mean.', ha='center', fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out_dir / 'kernels_baseline.png', dpi=160, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()

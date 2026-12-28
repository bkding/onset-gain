import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from onset_gain import gain_split, kueper, thapa, way
from onset_gain.cli import add_dataset_args, add_holdout_arg, add_stage2_args, participants
from onset_gain.config import MIN_RT
from onset_gain.gain import load_scores, main_mode
from onset_gain.online import flip_p
from onset_gain.runs import TEST
from onset_gain.slots import PRE_KEYS, boot_ci, by_pid, holm

# Known signals, dev runs only: WAY EMG at onset, and EEG with the injected 10 uV potential at the
# injected leads.
KNOWN_EMG      = ('+0.00',)
KNOWN_INJECTED = ('-0.50', '-0.20', '+0.00')
INJECTED       = 'EEG injected'

# Gains to split, with the signal label of their rows: the two-stage EEG gain, EEGNet at its
# leads, and the conditional feature model; its EMG fit on WAY is the known signal.
SIGNALS         = {'EEG': 'EEG', 'EEGNet': 'EEGNet', 'conditional': 'conditional EEG'}
CONDITIONAL_EMG = 'conditional EMG'
EEGNET_KEYS     = ('-0.50', '+0.00')

# Fold columns summed per participant.
SUMS = ['n_trials', 'n_pos', 'll0', 'll1', 'when0', 'which0', 'when1', 'which1', 'whichU',
        'n_sum', 'ceil_sum', 'n_single']

# Terms that must be finite in every fold and participant row.
FOLD_TERMS    = ['ll0', 'll1', 'when0', 'which0', 'when1', 'which1', 'whichU']
SUBJECT_TERMS = ['dI', 'when', 'which', 'balance']

# Check limits.
TOL_LL    = 1e-4  # nats, refit fold against the second-stage gain
TOL_DI    = 1e-6  # bits/trial, participant gain against the second-stage gain
TOL_SPLIT = 1e-10 # bits/trial, when plus which against the gain
TOL_TIME  = 1e-9  # s, grid step, anchors and grid start

# Figure.
DATASETS = ('way', 'thapa', 'kueper')
NAMES    = {'way': 'WAY', 'thapa': 'Thapa', 'kueper': 'Kueper'}
INK      = '#142A40'
MUTED    = '#485F72'
RULE     = '#96A9B7'
GRID     = '#D9E2E9'
EEG      = '#1366AE'
TIMING   = '#405568'
STYLE    = {'font.family': 'DejaVu Sans', 'font.size': 8, 'text.color': INK,
            'axes.labelcolor': INK, 'axes.titlecolor': INK, 'axes.spines.top': False,
            'axes.spines.right': False, 'axes.linewidth': .6, 'axes.edgecolor': RULE,
            'axes.axisbelow': True, 'axes.grid': False, 'xtick.color': MUTED,
            'ytick.color': MUTED, 'grid.color': GRID, 'grid.linewidth': .45,
            'legend.frameon': False, 'lines.solid_capstyle': 'round',
            'lines.solid_joinstyle': 'round', 'pdf.fonttype': 42}


def main():
    parser = argparse.ArgumentParser(description='Gain split: the information gain of EEG over '
                                                 'the timing model, per stratum of task time, into '
                                                 'how many trials start and which ones.')
    add_dataset_args(parser)
    parser.add_argument('--scores', required=True,
                        help='second-stage gain folder, then the fit folders it read, '
                             'comma-separated, the first one wins')
    parser.add_argument('--injected', help='gain folder of the injected potential, then its '
                                           'timing folder; known signal, dev runs only')
    parser.add_argument('--signal', choices=tuple(SIGNALS), default='EEG',
                        help='gain to split: the two-stage EEG gain, EEGNet over timing, or the '
                             'conditional feature model (with --conditional)')
    parser.add_argument('--conditional', help='conditional_gain folder: logit_<pid>.npz and '
                                              'conditional_<pid>.csv')
    parser.add_argument('--out', default='split_out')
    parser.add_argument('--stage', choices=('split', 'summarize'), default='split')
    add_stage2_args(parser)
    add_holdout_arg(parser)
    args = parser.parse_args()
    if args.injected and args.holdout:
        parser.error('known signals run on dev runs only, without --holdout')
    if args.injected and args.signal != 'EEG':
        parser.error('the injected potential goes with the EEG gain')
    if (args.signal == 'conditional') != bool(args.conditional):
        parser.error('--conditional goes with --signal conditional')

    out_dir = Path(args.out)
    (out_dir / 'folds').mkdir(parents=True, exist_ok=True)
    pids = participants(args)
    if args.stage == 'split':
        for pid in pids:
            split_subject(args, pid, out_dir)
    else:
        summarize(args, pids, out_dir)


def split_subject(args, pid, out_dir):
    # Signals: (name, folders, added input, leads); known signals only without --holdout.
    ds = args.dataset
    if args.signal == 'EEG':
        jobs = [('EEG', args.scores, 'EEG', PRE_KEYS)]
        if ds == 'way' and not args.holdout:
            jobs.append(('EMG', args.scores, 'EMG', PRE_KEYS))
        if args.injected:
            jobs.append((INJECTED, args.injected, 'EEG', KNOWN_INJECTED))
    elif args.signal == 'EEGNet':
        jobs = [('EEGNet', args.scores, 'EEGNet', EEGNET_KEYS)]
    else:
        jobs = [(SIGNALS['conditional'], args.scores, 'EEG', PRE_KEYS)]
        if ds == 'way' and not args.holdout:
            jobs.append((CONDITIONAL_EMG, args.scores, 'EMG', KNOWN_EMG))
    arrs   = {d: load_scores(d.split(','), pid) for _, d, _, _ in jobs}
    units  = {d: gain_split.split_units(arr, args.holdout, pid) for d, arr in arrs.items()}
    ev     = _events(args, pid, sorted(set().union(*units.values())))
    logits = _logits(args, pid) if args.conditional else None

    rows, cache = [], {}
    for signal, d, added, keys in jobs:
        lg = None if logits is None else logits.get(added, {})
        rows += gain_split.split_rows(ds, pid, signal, arrs[d], ev, units[d], ('Time',), (added,),
                                      keys, args.stage2_c, main_mode(args), args.score_clip, cache,
                                      lg)
    pd.DataFrame(rows).to_csv(out_dir / 'folds' / f'{ds}_{pid}.csv', index=False)
    print(f'{pid}: {len(rows)} rows, split {units[args.scores]}, test runs '
          f'{"scored" if args.holdout == TEST else "untouched"}', flush=True)


def summarize(args, pids, out_dir):
    ds = args.dataset
    df = pd.concat([pd.read_csv(out_dir / 'folds' / f'{ds}_{p}.csv', dtype={'key': str, 'pid': str})
                    for p in pids], ignore_index=True)
    if (df['signal'] == INJECTED).any() and not args.injected:
        raise ValueError(f'{ds}: folds hold injected-potential rows; pass --injected as in the '
                         'split stage')
    main  = SIGNALS[args.signal]
    other = set(df['signal']) - {main, 'EMG', INJECTED, CONDITIONAL_EMG}
    if other or (args.signal != 'EEG' and (df['signal'] == 'EEG').any()):
        raise ValueError(f'{ds}: folds hold {sorted(set(df["signal"]))}, not the {main} gain; '
                         'split each gain into its own --out')
    s  = by_pid(_subjects(df), ['dataset', 'signal', 'binning', 'key'])
    _checks(args, df, s, out_dir)
    _known(s, ds, out_dir)

    # Participants and groups, the split gain over timing.
    s = s[s['signal'] == main]
    s.to_csv(out_dir / f'subject_split_{ds}.csv', index=False)
    rows = []
    for (d, binning, k), g in s.groupby(['dataset', 'binning', 'key']):
        r = _describe(g, ['dI', 'when', 'which', 'balance', 'ceiling', 'mean_n', 'single'])
        rows.append({'dataset': d, 'binning': binning, 'key': k, **r,
                     'which_n_pos': int((g['which'] > 0).sum()), 'which_p': flip_p(g['which'])})
    t = pd.DataFrame(rows)
    t['share'] = t['which'] / t['dI']
    t['which_p_holm'] = np.nan
    for _, g in t.groupby(['dataset', 'binning']):
        pre = g[g['key'].isin(PRE_KEYS)]
        t.loc[pre.index, 'which_p_holm'] = holm(pre['which_p'].to_numpy())

    # Holm decision of the gain itself: the second-stage table for EEG, else from the participants.
    if args.signal == 'EEG':
        ref = pd.read_csv(Path(args.scores.split(',')[0]) / 'group_gain.csv', dtype={'key': str})
        ref = ref[(ref['comparison'] == 'EEG|Time') & (ref['mode'] == main_mode(args))]
        ref = (ref.assign(dataset=ds)[['dataset', 'key', 'dI_mean', 'p_holm']]
                  .rename(columns={'dI_mean': 'dI_main', 'p_holm': 'dI_p_holm'}))
    else:
        ref = _gain_holm(s, ds)
    t = t.merge(ref, on=['dataset', 'key'], how='left')
    order = {k: i for i, k in enumerate(PRE_KEYS)}
    t = t.assign(o=t['key'].map(order)).sort_values(['binning', 'dataset', 'o']).drop(columns='o')
    t.to_csv(out_dir / f'group_split_{ds}.csv', index=False)
    show = ['key', 'n', 'dI', 'dI_p_holm', 'when', 'which', 'which_lo', 'which_hi', 'which_n_pos',
            'which_p_holm', 'share', 'ceiling', 'balance', 'mean_n', 'single']
    for binning in gain_split.BINNINGS:
        print(f'--- {ds} {binning}')
        print(t.loc[t['binning'] == binning, show].to_string(index=False,
                                                              float_format=lambda x: f'{x:.4g}'))
    missing = [d for d in DATASETS if not (out_dir / f'group_split_{d}.csv').exists()]
    if missing:
        print(f'figure: waiting for {", ".join(missing)}')
    else:
        figure(out_dir)


def figure(out_dir):
    # Panels by dataset: whole gain, "which" with its interval, "when"; rings where "which" passes
    # Holm.
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(7.0, 2.3), sharex=True)
    for ax, ds in zip(axes, DATASETS):
        g = pd.read_csv(out_dir / f'group_split_{ds}.csv', dtype={'key': str})
        g = g[g['binning'] == 'w50'].assign(u=lambda d: d['key'].astype(float)).sort_values('u')
        ax.axhline(0, color=RULE, lw=.6)
        ax.fill_between(g['u'], g['which_lo'], g['which_hi'], color=EEG, alpha=.18, lw=0)
        ax.plot(g['u'], g['dI'], color=INK, lw=1.2, marker='o', ms=3.2, label='Whole gain')
        ax.plot(g['u'], g['which'], color=EEG, lw=1.6, marker='o', ms=3.6, mec='white', mew=.6,
                label='Which trial')
        ax.plot(g['u'], g['when'], color=TIMING, lw=1.2, ls=(0, (3, 2)), label='When')
        sig = g['which_p_holm'] < 0.05
        ax.plot(g.loc[sig, 'u'], g.loc[sig, 'which'], ls='none', marker='o', ms=6.5, mfc='none',
                mec=EEG, mew=.9)
        ax.set_title(NAMES[ds], loc='left', fontsize=8.5)
        ax.set_xlabel('Lead u (s)')
        ax.set_xticks([-1, -0.5, 0])
        ax.grid(axis='y')
    axes[0].set_ylabel('Gain over timing (bits/trial)')
    ring = plt.Line2D([], [], ls='none', marker='o', ms=6.5, mfc='none', mec=EEG, mew=.9,
                      label='Which trial, Holm p < 0.05')
    fig.legend(handles=axes[0].get_legend_handles_labels()[0] + [ring], loc='upper center',
               ncol=4, fontsize=7, handlelength=2.2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    for ext in ('png', 'pdf'):
        fig.savefig(out_dir / f'split.{ext}', dpi=300)
    plt.close(fig)


def _events(args, pid, units):
    # Per run to split: state events, anchors, valid onsets and the grid start; test runs only with
    # --holdout test.
    test, out = args.holdout == TEST, {}
    if args.dataset == 'way':
        pdir  = Path(args.data_root) / f'P{pid}'
        lifts = way.load_lifts(pdir, pid, args.labels or way.MAIN_LABELS, test)
        leds  = way.load_led_off(pdir, pid)
        dev, test_runs = way.split_runs(lifts)
        gain_split.check_units(pid, units, dev, test_runs if test else [])
        for run in units:
            led = leds[leds['run'] == run]
            ev  = lifts[lifts['run'] == run]
            ok  = ev['hand_start'].notna() & (ev['rt'] >= MIN_RT)
            out[run] = {'on': led['led_on'].to_numpy(), 'off': led['led_off'].to_numpy(),
                        'onsets': ev.loc[ok, 'hand_start'].to_numpy(), 't0': way.WARMUP}
    elif args.dataset == 'thapa':
        ev_all = thapa.read_events(args.events, pid, args.labels, test)
        is_test = ev_all['test'].eq(True) if test else pd.Series(False, index=ev_all.index)
        gain_split.check_units(pid, units, ev_all.loc[~is_test, 'run'], ev_all.loc[is_test, 'run'])
        runs = {int(run): ev for (_, run), ev in ev_all.groupby(['ses', 'run'])}
        for run in units:
            ev = runs[run].sort_values('tone').reset_index(drop=True)
            out[run] = {'on': ev['tone'].to_numpy(), 'off': ev['end'].to_numpy(),
                        'onsets': ev.loc[ev['valid'].astype(bool), 'onset'].to_numpy(),
                        't0': thapa.WARMUP}
    else:
        sets = kueper.dev_sets(pd.read_csv(args.events), pid, test)
        gain_split.check_units(pid, units, sets.loc[sets['split'] != TEST, 'set'],
                               sets.loc[sets['split'] == TEST, 'set'])
        for r in sets[sets['set'].isin(units)].itertuples():
            mk = kueper.read_markers(Path(args.data_root) / r.file)
            mv = kueper.movements(mk, 's22')
            out[int(r.set)] = {'mk': mk, 'push': kueper.marker_times(mk, kueper.PUSH),
                               'onsets': mv.loc[mv['valid'], 'onset'].to_numpy(),
                               't0': kueper.session_span(mk, np.inf)[0]}
    return out


def _subjects(df):
    s = df.groupby(['dataset', 'signal', 'binning', 'key', 'pid'])[SUMS].sum().reset_index()
    z = s['n_trials'] * np.log(2)
    s['dI']      = (s['ll1'] - s['ll0']) / z
    s['when']    = (s['when1'] - s['when0']) / z
    s['which']   = (s['which1'] - s['which0']) / z
    s['balance'] = (s['which0'] - s['whichU']) / z
    s['ceiling'] = s['ceil_sum'] / s['n_pos']
    s['mean_n']  = s['n_sum'] / s['n_pos']
    s['single']  = s['n_single'] / s['n_pos']
    s['id_gap']  = (s['when'] + s['which'] - s['dI']).abs()
    return s


def _checks(args, df, s, out_dir):
    # Refit folds and participant gains against the second-stage tables, when plus which against
    # the gain with every term finite, and the grid, anchors, labels and strata; stops on failure.
    ds, w50 = args.dataset, df[df['binning'] == 'w50']
    gaps, refs, missing = [], [], 0
    for (signal, pid), g in w50.groupby(['signal', 'pid']):
        ref = _reference(args, signal, pid)
        m = g.merge(ref, on=['key', 'held'], how='outer', suffixes=('', '_ref'), indicator=True)
        missing += int((m['_merge'] != 'both').sum())
        m = m[m['_merge'] == 'both']
        refs.append(m.assign(signal=signal, pid=pid)[['signal', 'pid', 'key', 'll0_ref', 'll1_ref',
                                                      'n_trials_ref']])
        gaps.append(pd.DataFrame({
            'dataset': ds, 'signal': signal, 'pid': pid, 'key': m['key'], 'held': m['held'],
            'll0_gap': (m['ll0'] - m['ll0_ref']).abs(), 'll1_gap': (m['ll1'] - m['ll1_ref']).abs(),
            'count_ok': (m['n_trials'] == m['n_trials_ref']) & (m['n_pos'] == m['n_pos_ref'])
                        & (m['n_neg'] == m['n_neg_ref'])}))
    gaps = pd.concat(gaps, ignore_index=True)
    gaps.to_csv(out_dir / f'refit_folds_{ds}.csv', index=False)

    # Participant gains against the second-stage table; for EEGNet and the conditional model,
    # against the sum of their reference folds.
    sub_gap = []
    if args.signal == 'EEG':
        ref = pd.read_csv(Path(args.scores.split(',')[0]) / 'subject_gain.csv',
                          dtype={'key': str, 'pid': str})
        ref = ref[ref['mode'] == main_mode(args)]
        for signal, comp in (('EEG', 'EEG|Time'), ('EMG', 'EMG|Time')):
            a = s[(s['signal'] == signal) & (s['binning'] == 'w50')]
            m = a.merge(ref[ref['comparison'] == comp], on=['pid', 'key'], suffixes=('', '_ref'))
            sub_gap += list((m['dI'] - m['dI_ref']).abs())
    else:
        r = pd.concat(refs).groupby(['signal', 'pid', 'key'])[['ll0_ref', 'll1_ref',
                                                               'n_trials_ref']].sum()
        r['dI_ref'] = (r['ll1_ref'] - r['ll0_ref']) / (r['n_trials_ref'] * np.log(2))
        m = s[s['binning'] == 'w50'].merge(r.reset_index(), on=['signal', 'pid', 'key'])
        sub_gap += list((m['dI'] - m['dI_ref']).abs())

    refit = {'folds': len(gaps), 'missing': missing, 'll0_max': gaps['ll0_gap'].max(),
             'll1_max': gaps['ll1_gap'].max(), 'counts_ok': bool(gaps['count_ok'].all()),
             'subject_dI_max': max(sub_gap)}
    sums  = {'fold_nats_max': float(max((df['when0'] + df['which0'] - df['ll0']).abs().max(),
                                        (df['when1'] + df['which1'] - df['ll1']).abs().max())),
             'subject_bits_max': float(s['id_gap'].max()),
             'nonfinite': int((~np.isfinite(df[FOLD_TERMS].to_numpy(float))).sum()
                              + (~np.isfinite(s[SUBJECT_TERMS].to_numpy(float))).sum())}
    grid  = {'len_ok': bool(df['len_ok'].all()), 'dup': int(df['dup'].sum()),
             'tau_dev_max': float(df['tau_dev'].max()), 'grid_dev_max': float(df['grid_dev'].max()),
             't0_dev_max': float(df['t0_dev'].max()), 'align_bad': int(df['align_bad'].sum()),
             'align_runs': int(df.loc[df['binning'] == 'w50', 'align_runs'].sum())}
    ok_refit = (refit['missing'] == 0 and refit['ll0_max'] <= TOL_LL
                and refit['ll1_max'] <= TOL_LL and refit['counts_ok']
                and refit['subject_dI_max'] <= TOL_DI)
    ok_sums  = sums['subject_bits_max'] <= TOL_SPLIT and sums['nonfinite'] == 0
    ok_grid  = (grid['len_ok'] and grid['dup'] == 0 and grid['tau_dev_max'] <= TOL_TIME
                and grid['grid_dev_max'] <= TOL_TIME and grid['t0_dev_max'] <= TOL_TIME
                and grid['align_bad'] == 0)
    rows = [{'check': c, 'dataset': ds, **d, 'pass': ok}
            for c, d, ok in (('refit', refit, ok_refit), ('sums', sums, ok_sums),
                             ('grid', grid, ok_grid))]
    pd.DataFrame(rows).to_csv(out_dir / f'checks_{ds}.csv', index=False)
    for r in rows:
        print(r)
    bad = [r['check'] for r in rows if not r['pass']]
    if bad:
        raise SystemExit(f'{ds}: checks failed: {", ".join(bad)}')


def _known(s, ds, out_dir):
    # Known signals: a positive part in "which", at least half the ceiling.
    s, out = s[s['binning'] == 'w50'], []
    emg = s[s['signal'].isin(('EMG', CONDITIONAL_EMG)) & s['key'].isin(KNOWN_EMG)]
    for (signal, k), g in emg.groupby(['signal', 'key']):
        r = _describe(g, ['dI', 'which', 'when', 'ceiling'])
        out.append({'dataset': ds, 'signal': signal, 'key': k, **r})
    a = s[s['signal'] == INJECTED]
    b = s[s['signal'] == 'EEG']
    m = a.merge(b, on=['pid', 'key'], suffixes=('', '_base'))
    m['dI'], m['which'], m['when'] = (m['dI'] - m['dI_base'], m['which'] - m['which_base'],
                                      m['when'] - m['when_base'])
    for k, g in m[m['key'].isin(KNOWN_INJECTED)].groupby('key'):
        r = _describe(g, ['dI', 'which', 'when', 'ceiling'])
        out.append({'dataset': ds, 'signal': f'{INJECTED} minus EEG', 'key': k, **r})
    if not out:
        return
    out = pd.DataFrame(out)
    out['share'] = out['which'] / out['dI']
    out['pass']  = (out['which'] > 0) & (out['share'] >= out['ceiling'] / 2)
    out.to_csv(out_dir / f'known_{ds}.csv', index=False)
    print(out[['dataset', 'signal', 'key', 'n', 'dI', 'which', 'which_lo', 'which_hi', 'share',
               'ceiling', 'pass']].to_string(index=False))
    print('known signals', 'pass' if out['pass'].all() else 'FAIL')


def _reference(args, signal, pid):
    # Second-stage folds of the added input; for the conditional model its own fold table gives
    # the M1 log-likelihood and counts, the second stage M0.
    d     = (args.injected if signal == INJECTED else args.scores).split(',')[0]
    g     = pd.read_csv(Path(d) / f'gain_{pid}.csv', dtype={'key': str})
    added = {'EMG': 'EMG', CONDITIONAL_EMG: 'EMG', 'EEGNet': 'EEGNet'}.get(signal, 'EEG')
    keys  = {INJECTED: KNOWN_INJECTED, 'EEGNet': EEGNET_KEYS,
             CONDITIONAL_EMG: KNOWN_EMG}.get(signal, PRE_KEYS)
    g = g[(g['comparison'] == f'{added}|Time') & (g['mode'] == main_mode(args))
          & g['key'].isin(keys)]
    if signal not in (SIGNALS['conditional'], CONDITIONAL_EMG):
        return g
    c = pd.read_csv(Path(args.conditional) / f'conditional_{pid}.csv', dtype={'key': str})
    c = c[(c['signal'] == added) & c['key'].isin(keys)][['key', 'held', 'll', 'n_pos', 'n_neg']]
    return (g.drop(columns=['ll1', 'n_pos', 'n_neg'])
             .merge(c.rename(columns={'ll': 'll1'}), on=['key', 'held'], how='outer'))


def _logits(args, pid):
    # Conditional-model logits: added input -> lead|unit -> held-out logits.
    z, out = np.load(Path(args.conditional) / f'logit_{pid}.npz'), {}
    for key in z.files:
        name, k, held = key.split('|')
        out.setdefault(name, {})[f'{k}|{held}'] = z[key]
    return out


def _gain_holm(s, ds):
    # Whole gain per lead from the participants, sign-flip p and Holm over the split's leads.
    g = s[s['binning'] == 'w50']
    t = pd.DataFrame([{'dataset': ds, 'key': k, 'dI_main': x['dI'].mean(), 'p': flip_p(x['dI'])}
                      for k, x in g.groupby('key')])
    t['dI_p_holm'] = holm(t['p'].to_numpy())
    return t.drop(columns='p')


def _describe(g, cols):
    row = {'n': len(g)}
    for c in cols:
        x = g[c].to_numpy(float)
        lo, hi = boot_ci(x)
        row.update({c: x.mean(), f'{c}_lo': lo, f'{c}_hi': hi})
    return row


if __name__ == '__main__':
    main()

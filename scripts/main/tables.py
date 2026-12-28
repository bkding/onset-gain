import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from onset_gain.conditional import C_SIGNAL
from onset_gain.online import flip_p
from onset_gain.slots import PRE_KEYS, POST_KEYS, boot_ci, by_pid, check_finite, holm

# Datasets and the second-stage mode of the main analysis.
DATASETS = ('way', 'thapa', 'kueper')
MODE     = 'strict'

# Information-gain rows per dataset: comparison -> name in the tables.
GAIN_ROWS = {'way':    {'Time|-': 'Timing', 'EEG|Time': 'EEG over timing',
                        'EMG|Time': 'EMG over timing', 'EEG+EMG|Time': 'EEG and EMG over timing',
                        'EEG|Time+EMG': 'EEG over timing and EMG'},
             'thapa':  {'Time|-': 'Timing', 'EEG|Time': 'EEG over timing'},
             'kueper': {'Time|-': 'Timing', 'EEG|Time': 'EEG over timing'}}
KEY_ORDER = PRE_KEYS + POST_KEYS + ('det',)

# Positive control: WAY EMG over timing at onset, at least 10 of 12 positive and Holm p < 0.05.
CONTROL = ('EMG|Time', '+0.00', 10, 0.05)

# EEGNet: lead slots and the Holm set.
EEGNET_KEYS = ('-0.50', '+0.00')
EXTREME     = 20.0 # nat per trial in one held-out run

# Conditional feature model: signals per dataset, quantities and comparisons of its two gains.
CONDITIONAL = {'way': ('EEG', 'EMG'), 'thapa': ('EEG',), 'kueper': ('EEG',)}
CONDITIONAL_ROWS = (('dI', 'Conditional {s} over timing', '{s} features|Time'),
                    ('diff', 'Conditional minus two-stage {s}', '{s} features - {s}'))

# Gain split, main binning: estimators with their step and subfolder; Thapa onset sensitivity with
# dataset onsets on the trials valid under both onsets, and with kinematic onsets on the trials
# valid under them.
SPLIT_BINNING = 'w50'
SPLITS = {'two-stage':                                ('summary', 'gain_split', ''),
          'conditional':                              ('summary', 'gain_split_conditional', ''),
          'EEGNet':                                   ('summary', 'gain_split_eegnet', ''),
          'two-stage, dataset onsets, common trials': ('thapa', 'gain_split_onsets', 'common'),
          'two-stage, kinematic onsets':              ('thapa', 'gain_split_onsets', 'audit')}

# Per-trial likelihood ratios 2^x of these quantities; paired differences (name, estimator,
# reference, quantities, scored on the same rows) per participant, lead and stratum, estimates and
# intervals only.
SPLIT_RATIOS = ('dI', 'which')
SPLIT_DIFFS  = (('conditional minus two-stage', 'conditional', 'two-stage', ('which',), True),
                ('EEGNet minus two-stage', 'EEGNet', 'two-stage', ('which',), True),
                ('dataset onsets on common trials minus kinematic onsets',
                 'two-stage, dataset onsets, common trials', 'two-stage, kinematic onsets',
                 ('dI', 'when', 'which'), False))

# Thapa trials valid under each onset definition; the onset analyses use the same trials only
# where none is valid under the kinematic onsets alone.
OVERLAP = ('trials', 'valid_dataset', 'valid_kinematic', 'valid_both', 'dataset_only',
           'kinematic_only')

# Paired lead contrast of the two-stage EEG gain: (later slot, earlier slot), per dataset.
CONTRAST      = ('-0.10', '-0.50')
CONTRAST_SETS = ('thapa', 'kueper')

# Injection: amplitudes, lead slots, test level.
AMPS     = (2, 5, 10, 20) # uV
INJ_KEYS = ('-0.50', '-0.20', '+0.00')
ALPHA    = 0.05

# Detection: windows and actual false-alarm rates of the cell table, rate of the curve.
WINDOWS    = ('end+0.00', 'end+0.15')
RATES      = (0.5, 1.0, 2.0)
CURVE_RATE = 1.0

# Window-level AUC: WAY matched-rest models, Kueper task-timing feature.
WAY_WINDOW    = ('Cue (LED on)', 'EMG', 'EEG', 'EEG+EMG')
KUEPER_WINDOW = ('Time since last movement', 'EEG')

# Deconvolution: main quantities of the EEG score.
DECONV = ('d_led', 'd_hand_pre', 'led_minus_pre', 'd_hand_post', 'd_shared')


def main():
    parser = argparse.ArgumentParser(description='Main tables of the paper from the output '
                                                 'folders listed by reproduce.sh.')
    parser.add_argument('steps', help='steps_<clip>.txt written by reproduce.sh')
    parser.add_argument('--off', help='steps_off.txt, for the clip on-off comparison')
    parser.add_argument('--held', action='store_true',
                        help='tables of a --holdout run: only the steps of the held-out pipeline, '
                             'whose folders lie in that of the steps file; development analyses '
                             '(injection, window-level AUC, deconvolution) are left out')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dirs = read_steps(args.steps, args.held)
    ran  = lambda analysis, ds: (dirs.get(f'main.{ds}.{analysis}') or Path('-')).exists()

    # Information gain, positive control and first-stage AUC.
    sets = [ds for ds in DATASETS if ran('information_gain', ds)]
    gain = [gain_rows(dirs, ds) for ds in sets]
    if ran('information_gain_audit', 'thapa'):
        gain.append(gain_rows(dirs, 'thapa', 'information_gain_audit', 'thapa, kinematic onsets'))
    nets = [eegnet_rows(dirs, ds) for ds in sets if ran('eegnet', ds)]
    gain = pd.concat(gain + [g for g, _ in nets], ignore_index=True)
    gain.to_csv(out / 'gain.csv', index=False)
    wide(gain).to_csv(out / 'gain_wide.csv')
    if nets:
        pd.concat([e for _, e in nets], ignore_index=True).to_csv(out / 'eegnet_folds.csv',
                                                                  index=False)
    if 'way' in sets:
        positive_control(dirs).to_csv(out / 'positive_control.csv', index=False)
    slot_auc(dirs, sets).to_csv(out / 'slot_auc.csv', index=False)

    # Conditional feature model, its EMG positive control, and the paired lead contrast.
    cond = [conditional(dirs, ds) for ds in sets if ran('conditional_gain', ds)]
    if cond:
        subj, group, fits = (pd.concat([x[i] for x in cond], ignore_index=True) for i in range(3))
        subj.to_csv(out / 'conditional_subjects.csv', index=False)
        group.to_csv(out / 'conditional_gain.csv', index=False)
        fits.to_csv(out / 'conditional_fits.csv', index=False)
        if (group['comparison'] == 'EMG features|Time').any():
            conditional_control(group).to_csv(out / 'conditional_control.csv', index=False)
    lead = [lead_contrast(dirs, ds) for ds in CONTRAST_SETS if ds in sets]
    if lead:
        pd.concat([s for s, _ in lead], ignore_index=True).to_csv(
            out / 'lead_contrast_subjects.csv', index=False)
        pd.DataFrame([g for _, g in lead]).to_csv(out / 'lead_contrast.csv', index=False)

    # Gain split: likelihood ratios per trial, paired differences between estimators, and the
    # participants and leads left out of a difference.
    split, pairs = split_table(dirs)
    if split is not None:
        split.to_csv(out / 'gain_split.csv', index=False)
        pairs.to_csv(out / 'gain_split_pairs.csv', index=False)
    if ran('trial_overlap', 'thapa'):
        onset_trials(dirs).to_csv(out / 'onset_trials.csv', index=False)

    # Injection.
    inj = [injection(dirs, ds) for ds in ('thapa', 'kueper') if ran('injection', ds)]
    if inj:
        for i, name in enumerate(('injection_subjects', 'injection', 'min_detectable')):
            pd.concat([x[i] for x in inj], ignore_index=True).to_csv(out / f'{name}.csv',
                                                                     index=False)

    # Detection.
    det = [detection(dirs, ds) for ds in DATASETS if ran('detection_curves', ds)]
    if det:
        cells = pd.concat([c for c, _ in det], ignore_index=True)
        cells.to_csv(out / 'detection.csv', index=False)
        pd.concat([t for _, t in det], ignore_index=True).to_csv(out / 'detection_tests.csv',
                                                                 index=False)
        cells[cells['rate'] == CURVE_RATE].pivot_table(
            index=['dataset', 'detector'], columns='window', values='detect').to_csv(
            out / 'detection_curve.csv')

    # Window level, deconvolution, clipping, and clip on against off.
    if all(ran(a, ds) for a in ('window_auc', 'timing_model') for ds in DATASETS):
        window_auc(dirs).to_csv(out / 'window_auc.csv', index=False)
    if ran('deconvolution', 'way') and ran('deconvolution_ica', 'thapa'):
        deconvolution(dirs).to_csv(out / 'deconvolution.csv', index=False)
    clip_gain, clip_det = clipped(dirs, sets)
    if clip_gain is not None:
        clip_gain.to_csv(out / 'clipped_gain.csv', index=False)
    if clip_det is not None:
        clip_det.to_csv(out / 'clipped_detection.csv', index=False)
    if args.off:
        on_off(read_steps(args.off, args.held), dirs, sets).to_csv(out / 'clip_on_off.csv',
                                                                   index=False)
    print(wide(gain).to_string())


def read_steps(path, held=False):
    # Step folders; for a --holdout run only those in the run's own folder, so that no development
    # output enters a held-out table.
    rows = [line.split() for line in Path(path).read_text().splitlines() if line.strip()]
    base = Path(path).parent
    dirs = {s: (Path(d) if Path(d).is_absolute() else base / d) for s, d in rows}
    if held:
        root = base.resolve()
        dirs = {s: d for s, d in dirs.items() if root in d.resolve().parents}
    return dirs


def step(dirs, ds, analysis):
    return dirs[f'main.{ds}.{analysis}']


def gain_rows(dirs, ds, analysis='information_gain', name=None):
    g = pd.read_csv(step(dirs, ds, analysis) / 'group_gain.csv', dtype={'key': str})
    g = g[(g['mode'] == MODE) & g['comparison'].isin(GAIN_ROWS[ds])]
    g = g.assign(dataset=name or ds, quantity=g['comparison'].map(GAIN_ROWS[ds]))
    return g.rename(columns={'dI_mean': 'mean'})[
        ['dataset', 'quantity', 'comparison', 'key', 'n', 'mean', 'ci_low', 'ci_high', 'n_pos',
         'p', 'p_holm', 'auc_signal']]


def eegnet_rows(dirs, ds):
    folds = pd.concat([pd.read_csv(f, dtype={'key': str, 'pid': str})
                       for f in sorted(step(dirs, ds, 'eegnet').glob('gain_*.csv'))],
                      ignore_index=True)
    folds = folds[(folds['mode'] == MODE) & folds['key'].isin(EEGNET_KEYS)
                  & (folds['comparison'] == 'EEGNet|Time')]
    check_finite(folds, ['ll0', 'll1', 'n_trials'], f'{ds} EEGNet gain')
    net = _subject_gain(folds)
    lin = pd.read_csv(step(dirs, ds, 'information_gain') / 'subject_gain.csv',
                      dtype={'key': str, 'pid': str})
    lin = lin[(lin['comparison'] == 'EEG|Time') & (lin['mode'] == MODE)
              & lin['key'].isin(EEGNET_KEYS)][['pid', 'key', 'dI']]
    m = by_pid(net.merge(lin, on=['pid', 'key'], suffixes=('', '_linear')))
    m['diff'] = m['dI'] - m['dI_linear']
    rows = []
    for col, quantity, comparison in (('dI', 'EEGNet over timing', 'EEGNet|Time'),
                                      ('diff', 'EEGNet minus linear EEG', 'EEGNet - EEG')):
        part = [_group(g[col], ds, quantity, comparison, k) for k, g in m.groupby('key')]
        part = pd.DataFrame(part)
        if comparison == 'EEGNet|Time':
            part['p_holm'] = holm(part['p'].to_numpy())
        rows.append(part)
    folds = folds.assign(dataset=ds,
                         nat_per_trial=(folds['ll1'] - folds['ll0']) / folds['n_trials'])
    extreme = folds.loc[folds['nat_per_trial'].abs() > EXTREME,
                        ['dataset', 'pid', 'key', 'held', 'nat_per_trial', 'coef_added']]
    return pd.concat(rows, ignore_index=True), extreme


def positive_control(dirs):
    comp, key, min_pos, alpha = CONTROL
    g = pd.read_csv(step(dirs, 'way', 'information_gain') / 'group_gain.csv', dtype={'key': str})
    r = g[(g['mode'] == MODE) & (g['comparison'] == comp) & (g['key'] == key)].iloc[0]
    return pd.DataFrame([{'comparison': comp, 'key': key, 'n': r['n'], 'mean': r['dI_mean'],
                          'ci_low': r['ci_low'], 'ci_high': r['ci_high'], 'n_pos': r['n_pos'],
                          'p_holm': r['p_holm'],
                          'passed': bool(r['n_pos'] >= min_pos and r['p_holm'] < alpha)}])


def conditional(dirs, ds):
    # Conditional and two-stage gains on the same folds; per participant summed over folds.
    d = step(dirs, ds, 'conditional_gain')
    folds = pd.concat([pd.read_csv(f, dtype={'key': str})
                       for f in sorted(d.glob('conditional_*.csv'))], ignore_index=True)
    two = pd.read_csv(step(dirs, ds, 'information_gain') / 'gain_folds.csv', dtype={'key': str})
    two = two[(two['mode'] == MODE) & two['key'].isin(PRE_KEYS)]
    subj, group, fits = [], [], []
    for name in CONDITIONAL[ds]:
        f = folds[folds['signal'] == name]
        both = f.merge(two[two['comparison'] == f'{name}|Time'], on=['pid', 'key', 'held'],
                       suffixes=('', '_two_stage'))
        assert len(both) == len(f) == (two['comparison'] == f'{name}|Time').sum(), \
            f'{ds} {name}: folds differ from the two-stage gain'
        assert (both['n_pos'] == both['n_pos_two_stage']).all() \
            and (both['n_neg'] == both['n_neg_two_stage']).all(), f'{ds} {name}: rows differ'
        check_finite(both, ['ll0', 'll1', 'll', 'n_trials'], f'{ds} conditional {name} gain')
        s = (both.groupby(['pid', 'key'])
                 .agg(ll0=('ll0', 'sum'), ll1=('ll1', 'sum'), ll=('ll', 'sum'),
                      n_trials=('n_trials', 'sum'))
                 .reset_index())
        bits = s['n_trials'] * np.log(2)
        s = s.assign(dataset=ds, signal=name, dI_two_stage=(s['ll1'] - s['ll0']) / bits,
                     dI=(s['ll'] - s['ll0']) / bits, diff=(s['ll'] - s['ll1']) / bits)
        subj.append(s)

        # Seven pre-onset slots per gain, Holm within each.
        for col, quantity, comparison in CONDITIONAL_ROWS:
            part = pd.DataFrame([_group(s.loc[s['key'] == k, col], ds, quantity.format(s=name),
                                        comparison.format(s=name), k) for k in PRE_KEYS])
            part['p_holm'] = holm(part['p'].to_numpy())
            part['two_stage'] = [s.loc[s['key'] == k, 'dI_two_stage'].mean() for k in PRE_KEYS]
            group.append(part)

        # Penalty choice, clipping and convergence of the outer fits.
        fits.append({'dataset': ds, 'signal': name, 'fits': len(f),
                     'c_lowest': int((f['c'] == C_SIGNAL[0]).sum()),
                     'c_highest': int((f['c'] == C_SIGNAL[-1]).sum()),
                     'n_eval': int((f['n_pos'] + f['n_neg']).sum()), 'n_low': int(f['n_low'].sum()),
                     'n_high': int(f['n_high'].sum()), 'max_iterations': int(f['iterations'].max()),
                     'unconverged': int((~f['converged']).sum())})
    return pd.concat(subj, ignore_index=True), pd.concat(group, ignore_index=True), \
        pd.DataFrame(fits)


def conditional_control(group):
    # EMG features over timing at onset, the same rule as the two-stage positive control.
    _, key, min_pos, alpha = CONTROL
    r = group[(group['comparison'] == 'EMG features|Time') & (group['key'] == key)].iloc[0]
    return pd.DataFrame([{'comparison': r['comparison'], 'key': key, 'n': r['n'],
                          'mean': r['mean'], 'ci_low': r['ci_low'], 'ci_high': r['ci_high'],
                          'n_pos': r['n_pos'], 'p_holm': r['p_holm'],
                          'passed': bool(r['n_pos'] >= min_pos and r['p_holm'] < alpha)}])


def lead_contrast(dirs, ds):
    # Two-stage EEG gain, later minus earlier slot, for participants with both; one test per set.
    s = pd.read_csv(step(dirs, ds, 'information_gain') / 'subject_gain.csv', dtype={'key': str})
    s = s[(s['comparison'] == 'EEG|Time') & (s['mode'] == MODE)].set_index('pid')
    late, early = (s[s['key'] == k][['n_trials', 'dI']] for k in CONTRAST)
    m = late.join(early, how='inner', lsuffix='_late', rsuffix='_early').sort_index()
    m = m.assign(dataset=ds, diff=m['dI_late'] - m['dI_early']).reset_index()
    d = m['diff'].to_numpy()
    lo, hi = boot_ci(d)
    return m, {'dataset': ds, 'late': CONTRAST[0], 'early': CONTRAST[1], 'n': len(d),
               'dI_late': m['dI_late'].mean(), 'dI_early': m['dI_early'].mean(),
               'mean': d.mean(), 'ci_low': lo, 'ci_high': hi, 'n_pos': int((d > 0).sum()),
               'p': flip_p(d)}


def split_table(dirs):
    # Group rows of each split, floats read exactly, with 2^x of the mean and the interval ends;
    # participants kept for the paired differences.
    subj, rows = {}, []
    for name, (where, analysis, sub) in SPLITS.items():
        d = dirs.get(f'main.{where}.{analysis}')
        if d is None or not (d / sub).exists():
            continue
        for ds in DATASETS:
            f = d / sub / f'group_split_{ds}.csv'
            if not f.exists():
                continue
            g = pd.read_csv(f, dtype={'key': str}, float_precision='round_trip')
            g = g[g['binning'] == SPLIT_BINNING].set_index('key')
            s = pd.read_csv(d / sub / f'subject_split_{ds}.csv', dtype={'key': str, 'pid': str},
                            float_precision='round_trip')
            s = s[s['binning'] == SPLIT_BINNING]
            subj[name, ds] = s
            for q in SPLIT_RATIOS:
                for k in _keys(g.index):
                    r = g.loc[k]
                    rows.append({'dataset': ds, 'estimator': name, 'quantity': q, 'key': k,
                                 'n': int(r['n']), 'mean': r[q], 'ci_low': r[f'{q}_lo'],
                                 'ci_high': r[f'{q}_hi'],
                                 'n_pos': int((s.loc[s['key'] == k, q] > 0).sum()),
                                 'ratio': 2.0 ** r[q], 'ratio_low': 2.0 ** r[f'{q}_lo'],
                                 'ratio_high': 2.0 ** r[f'{q}_hi']})

    # Estimator minus reference per participant and lead, at the estimator's leads, on the pairs
    # both splits have; a lead with a failed pair gets no estimate.
    pairs = []
    for label, name, ref, quantities, same in SPLIT_DIFFS:
        for ds in DATASETS:
            if (name, ds) not in subj or (ref, ds) not in subj:
                continue
            m = _pairs(subj[name, ds], subj[ref, ds], quantities, same)
            pairs.append(m.loc[m['reason'] != '', ['pid', 'key', 'reason', 'failed']]
                          .assign(dataset=ds, estimator=label))
            for q in quantities:
                for k in _keys(m['key']):
                    g = m[m['key'] == k]
                    ok = g[g['reason'] == '']
                    x = (ok[q] - ok[f'{q}_ref']).to_numpy()
                    failed = int(g['failed'].sum())
                    lo, hi = (np.nan, np.nan) if failed else boot_ci(x)
                    rows.append({'dataset': ds, 'estimator': label, 'quantity': q, 'key': k,
                                 'n': len(x), 'mean': np.nan if failed or not len(x) else x.mean(),
                                 'ci_low': lo, 'ci_high': hi, 'n_pos': int((x > 0).sum()),
                                 'n_missing': len(g) - len(ok) - failed, 'n_failed': failed})
    if not rows:
        return None, None
    cols = ['dataset', 'estimator', 'quantity', 'key', 'n', 'mean', 'ci_low', 'ci_high', 'n_pos',
            'ratio', 'ratio_low', 'ratio_high', 'n_missing', 'n_failed']
    pairs = pd.concat(pairs, ignore_index=True) if pairs else pd.DataFrame()
    return pd.DataFrame(rows).reindex(columns=cols), \
        pairs.reindex(columns=['dataset', 'estimator', 'key', 'pid', 'reason', 'failed'])


def onset_trials(dirs):
    # Per participant and over all, for the held-out and the training units, or the dev runs.
    t = pd.read_csv(step(dirs, 'thapa', 'trial_overlap') / 'trial_overlap.csv')
    rest = 'training' if t['held'].any() else 'development'
    t['units'] = np.where(t['held'], 'held out', rest)
    rows = []
    for units, g in t.groupby('units', sort=False):
        for pid, x in [*g.groupby('pid'), ('all', g)]:
            rows.append({'units': units, 'pid': pid, 'runs': len(x),
                         **{c: int(x[c].sum()) for c in OVERLAP},
                         'same_trials': bool((x['kinematic_only'] == 0).all())})
    return pd.DataFrame(rows)


def slot_auc(dirs, sets):
    rows = []
    for ds in sets:
        f = pd.read_csv(step(dirs, ds, 'information_gain') / 'gain_folds.csv', dtype={'key': str})
        f = f[(f['mode'] == MODE) & f['key'].isin(PRE_KEYS)]
        for key, k in f.groupby('key'):
            t = k[k['comparison'] == 'Time|-'].groupby('pid')['auc1'].mean()
            e = k[k['comparison'] == 'EEG|Time'].groupby('pid')['auc_signal'].mean()
            for model, v in (('Timing', t), ('EEG alone', e)):
                lo, hi = boot_ci(v)
                rows.append({'dataset': ds, 'key': key, 'model': model, 'n': len(v),
                             'auc': v.mean(), 'ci_low': lo, 'ci_high': hi})
    return _sort_keys(pd.DataFrame(rows), ['dataset', 'model'])


def injection(dirs, ds):
    base = _subject(step(dirs, ds, 'information_gain') / 'subject_gain.csv')
    parts = []
    for a in AMPS:
        inj = _subject(step(dirs, ds, 'injection') / f'A{a}' / 'subject_gain.csv')
        m = inj.merge(base, on=['pid', 'key'], suffixes=('_injected', '_uninjected'))
        parts.append(m.assign(dataset=ds, amp=a,
                              extra=m['dI_injected'] - m['dI_uninjected']))
    subj = pd.concat(parts, ignore_index=True)
    group = []
    for (a, k), g in subj.groupby(['amp', 'key']):
        d = g['extra'].to_numpy()
        lo, hi = boot_ci(d)
        ilo, ihi = boot_ci(g['dI_injected'])
        group.append({'dataset': ds, 'amp': a, 'key': k, 'n': len(d), 'extra': d.mean(),
                      'ci_low': lo, 'ci_high': hi, 'n_pos': int((d > 0).sum()), 'p': flip_p(d),
                      'dI_injected': g['dI_injected'].mean(), 'injected_ci_low': ilo,
                      'injected_ci_high': ihi, 'dI_uninjected': g['dI_uninjected'].mean()})
    group = pd.DataFrame(group)
    group['detected'] = (group['extra'] > 0) & (group['p'] < ALPHA)
    limit = []
    for k, g in group.groupby('key'):
        hit = g[g['detected']].sort_values('amp')
        limit.append({'dataset': ds, 'key': k,
                      'min_detectable_uV': hit['amp'].iloc[0] if len(hit) else np.nan,
                      'n_pos_at_min': hit['n_pos'].iloc[0] if len(hit) else np.nan})
    return subj, group, pd.DataFrame(limit)


def detection(dirs, ds):
    d = step(dirs, ds, 'detection_curves')
    per = pd.read_csv(d / 'operating_points_actual.csv')
    rows = []
    for (det, win, rate), g in per.groupby(['detector', 'window', 'rate']):
        lo, hi = boot_ci(g['detect_pct'])
        rlo, rhi = boot_ci(g['random_pct'])
        rows.append({'dataset': ds, 'detector': det, 'window': win, 'rate': rate,
                     'n': int(g['detect_pct'].notna().sum()), 'detect': g['detect_pct'].mean(),
                     'ci_low': lo, 'ci_high': hi, 'random': g['random_pct'].mean(),
                     'random_ci_low': rlo, 'random_ci_high': rhi, 'fp': g['fp_per_min'].mean(),
                     'lead_ms': g['lead_med_ms'].median()})
    tests = pd.read_csv(d / 'tests_actual.csv')
    tests = tests[tests['window'].isin(WINDOWS) & tests['rate'].isin(RATES)
                  & ~tests['test'].str.contains('Random')]
    return pd.DataFrame(rows), tests.assign(dataset=ds)


def window_auc(dirs):
    rows = []
    way = pd.read_csv(step(dirs, 'way', 'window_auc') / 'subject_auc.csv')
    for model in WAY_WINDOW:
        rows.append(_auc_row('way', 'matched', model, way[model]))
    thapa = pd.read_csv(step(dirs, 'thapa', 'window_auc') / 'subject_auc.csv', header=[0, 1],
                        index_col=0)
    for rest, model in thapa.columns:
        rows.append(_auc_row('thapa', rest, model, thapa[(rest, model)]))
    kueper = pd.read_csv(step(dirs, 'kueper', 'timing_model') / 'subject_auc.csv')
    for model in KUEPER_WINDOW:
        rows.append(_auc_row('kueper', 'all', model, kueper[model]))
    for ds in DATASETS:
        t = pd.read_csv(step(dirs, ds, 'timing_model') / 'subject_auc.csv')
        for model in ('Time', 'EEG', 'Time+EEG'):
            rows.append(_auc_row(ds, 'risk set', f'{model} (timing model folds)', t[model]))
    return pd.DataFrame(rows)


def deconvolution(dirs):
    rows = []
    for ds, analysis in (('way', 'deconvolution'), ('thapa', 'deconvolution_ica')):
        t = pd.read_csv(step(dirs, ds, analysis) / 'tests_split.csv')
        t = t[(t['signal'] == 'eeg_score') & t['quantity'].isin(DECONV)]
        rows.append(t.assign(dataset=ds))
    return pd.concat(rows, ignore_index=True)


def clipped(dirs, sets):
    gain, det = [], []
    for ds in sets:
        for analysis in ('information_gain', 'eegnet', 'detection_curves'):
            if not step(dirs, ds, analysis).exists():
                continue
            files = [f for f in sorted(step(dirs, ds, analysis).glob('clip_*.csv'))
                     if f.name != 'clip_folds.csv']
            if files:
                c = pd.concat([pd.read_csv(f, dtype={'key': str}) for f in files],
                              ignore_index=True).assign(dataset=ds, analysis=analysis)
                (det if analysis == 'detection_curves' else gain).append(c)
    g = d = None
    if gain:
        c = pd.concat(gain, ignore_index=True)
        c = c[(c['stage'] == 'M1') & (c['mode'] == MODE)]
        g = _clip_summary(c, ['dataset', 'analysis', 'comparison', 'key', 'column'])
    if det:
        d = _clip_summary(pd.concat(det, ignore_index=True), ['dataset', 'detector', 'role',
                                                               'column'])
    return g, d


def on_off(off, on, sets):
    rows = []
    for ds in sets:
        a = pd.read_csv(step(off, ds, 'information_gain') / 'group_gain.csv', dtype={'key': str})
        b = pd.read_csv(step(on, ds, 'information_gain') / 'group_gain.csv', dtype={'key': str})
        a, b = (x[(x['mode'] == MODE) & x['comparison'].isin(GAIN_ROWS[ds])] for x in (a, b))
        m = a.merge(b, on=['comparison', 'key'], suffixes=('_off', '_on'))
        m = m.assign(dataset=ds, holm_off=m['p_holm_off'] < ALPHA, holm_on=m['p_holm_on'] < ALPHA)
        rows.append(m[['dataset', 'comparison', 'key', 'dI_mean_off', 'dI_mean_on', 'n_pos_off',
                       'n_pos_on', 'p_holm_off', 'p_holm_on', 'holm_off', 'holm_on']])
    return _sort_keys(pd.concat(rows, ignore_index=True), ['dataset', 'comparison'])


def wide(gain):
    cell = gain.apply(lambda r: f"{r['mean']:+.3f}{_star(r)} ({int(r['n_pos'])}/{int(r['n'])})",
                      axis=1)
    w = gain.assign(cell=cell).pivot_table(index=['dataset', 'quantity'], columns='key',
                                           values='cell', aggfunc='first')
    return w[[k for k in KEY_ORDER if k in w.columns]]


def _star(r):
    return '*' if pd.notna(r.get('p_holm')) and r['p_holm'] < ALPHA else ''


def _clip_summary(c, keys):
    c = c.assign(clipped=(c['n_low'] + c['n_high']) > 0)
    g = (c.groupby(keys).agg(n=('n', 'sum'), n_low=('n_low', 'sum'), n_high=('n_high', 'sum'),
                             folds=('held', 'size'), folds_clipped=('clipped', 'sum'))
          .reset_index())
    g['frac_clipped'] = (g['n_low'] + g['n_high']) / g['n']
    return _sort_keys(g, keys[:-2]) if 'key' in keys else g


def _subject(path):
    s = pd.read_csv(path, dtype={'key': str, 'pid': str})
    s = s[(s['comparison'] == 'EEG|Time') & (s['mode'] == MODE) & s['key'].isin(INJ_KEYS)]
    return s[['pid', 'key', 'dI']]


def _subject_gain(folds):
    s = (folds.groupby(['pid', 'key'])
              .agg(ll0=('ll0', 'sum'), ll1=('ll1', 'sum'), n_trials=('n_trials', 'sum'))
              .reset_index())
    s['dI'] = (s['ll1'] - s['ll0']) / (s['n_trials'] * np.log(2))
    return s


def _group(x, ds, quantity, comparison, key):
    x = x.to_numpy()
    lo, hi = boot_ci(x)
    return {'dataset': ds, 'quantity': quantity, 'comparison': comparison, 'key': key,
            'n': len(x), 'mean': x.mean(), 'ci_low': lo, 'ci_high': hi,
            'n_pos': int((x > 0).sum()), 'p': flip_p(x), 'p_holm': np.nan}


def _auc_row(ds, rest, model, v):
    v = pd.to_numeric(v, errors='coerce').dropna()
    lo, hi = boot_ci(v)
    return {'dataset': ds, 'rest': rest, 'model': model, 'n': len(v), 'auc': v.mean(),
            'ci_low': lo, 'ci_high': hi}


def _pairs(a, b, quantities, same):
    # Every participant of either split at the estimator's leads, with the reason a pair is left
    # out. A lead missing on one side is normal under different onsets (no eligible trials), a
    # failure when both score the same rows; so are non-finite values and different rows.
    pids = sorted(set(a['pid']) | set(b['pid']))
    grid = pd.DataFrame([(p, k) for p in pids for k in _keys(a['key'])], columns=['pid', 'key'])
    cols = ['pid', 'key', 'n_trials', 'n_pos', *quantities]
    m = by_pid(grid.merge(a[cols], how='left', on=['pid', 'key'])
                   .merge(b[cols], how='left', on=['pid', 'key'], suffixes=('', '_ref')), ['key'])
    have, have_ref = m['n_trials'].notna(), m['n_trials_ref'].notna()
    both, one = have & have_ref, have != have_ref
    vals = m[[*quantities, *(f'{q}_ref' for q in quantities)]].to_numpy(float)
    bad  = both & ~np.isfinite(vals).all(axis=1)
    rows = both & same & ((m['n_trials'] != m['n_trials_ref']) | (m['n_pos'] != m['n_pos_ref']))
    side = np.where(have, 'reference', 'estimator')
    m['reason'] = np.select([bad, rows, one & same, one, ~have & ~have_ref],
                            ['non-finite value', 'different evaluation rows',
                             np.char.add('no estimate for the ', side),
                             np.char.add('no eligible trials for the ', side),
                             'no eligible trials for either'], default='')
    m['failed'] = bad | rows | (one & same)
    return m


def _keys(keys):
    keys = set(keys)
    return [k for k in KEY_ORDER if k in keys]


def _sort_keys(df, by):
    order = {k: i for i, k in enumerate(KEY_ORDER)}
    return (df.assign(_o=df['key'].map(order)).sort_values(by + ['_o'])
              .drop(columns='_o').reset_index(drop=True))


if __name__ == '__main__':
    main()

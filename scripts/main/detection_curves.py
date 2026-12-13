import argparse
import zlib
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from onset_gain import kueper, thapa, timing
from onset_gain.cli import add_dataset_args, add_holdout_arg, add_stage2_args, participants
from onset_gain.gain import load_scores, main_mode, stage2_train
from onset_gain.ica import load_cleaner
from onset_gain.online import (N_RANDOM, choose_threshold, detect_events, flip_p, prep_windows,
                                 random_events, score_events)
from onset_gain.runs import TEST, folds, load_runs
from onset_gain.slots import boot_ci, clip_counts, stage2_fit, stage2_logp
from onset_gain.way import MAIN_LABELS, load_lifts

# False-alarm budgets and hit windows: (before, after) onset.
FP_LEVELS   = (0.25, 0.5, 1.0, 2.0, 5.0) # per min
WIN_START   = 1.0                        # s
WIN_ENDS    = (-0.2, -0.1, 0.0, 0.15, 0.3, 0.5, 1.0)
SELECT      = 'end+0.15'
LIT_WINDOWS = {'lit_K2026': (0.75, 0.15, (2.0, 5.0)), 'lit_C2025': (0.5, 1.0, (1.0,))}
WINDOWS     = {**{f'end{e:+.2f}': (WIN_START, e, FP_LEVELS) for e in WIN_ENDS}, **LIT_WINDOWS}

# Detectors per dataset: name -> (stage-2 inputs or None for a first-stage score, score key).
DETECTORS = {'way':    ('Time', 'EEG', 'Time+EEG', 'EMG', 'EEG+EMG', 'Time+EMG'),
             'thapa':  ('Time', 'EEG', 'Time+EEG'),
             'kueper': ('Time', 'EEG', 'Time+EEG')}
STAGE2    = {'Time': ('Time',), 'Time+EEG': ('Time', 'EEG'), 'Time+EMG': ('Time', 'EMG')}

# Pre-specified paired tests and their operating point.
TESTS   = (('Time', 'EEG'), ('Time+EEG', 'Time'), ('EEGNet', 'EEG'))
TEST_AT = ('end+0.00', 1.0)

# Comparison at the actual false-alarm rate: best detection with actual rate at or below r.
ACTUAL_RATES = (0.5, 1.0, 2.0) # per min

# Random references and unscored grid points.
SEED     = 0
NO_SCORE = -1e9 # grid points without an out-of-sample score never trigger

# Clip counts with --score-clip, on the held run and the threshold runs.
CLIP_COLS = ('pid', 'detector', 'held', 'role', 'run', 'column', 'n', 'n_low', 'n_high',
             'frac_low', 'frac_high', 'lo', 'hi')


def main():
    parser = argparse.ArgumentParser(description='Detection rate over false-alarm budget and '
                                                 'hit-window end.')
    add_dataset_args(parser)
    parser.add_argument('scores', help='timing_model folder with --source timing_model, '
                                       'else information_gain folder')
    parser.add_argument('--source', choices=('timing_model', 'information_gain'),
                        default='information_gain')
    parser.add_argument('--extra', help='decoder slot folders, name=folder, comma-separated')
    parser.add_argument('--ica', help='ICA folder, --source timing_model only')
    parser.add_argument('--out', default='curves_out')
    parser.add_argument('--stage', choices=('fit', 'summarize', 'actual'), default='fit')
    parser.add_argument('--fp-levels', help='nominal budgets per min, comma-separated; every '
                                            'window then uses all of them')
    add_stage2_args(parser)
    parser.add_argument('--extra-alone', action='store_true',
                        help='extra decoders as standalone detectors only')
    parser.add_argument('--from-dir', help='actual stage: folder holding operating_points.csv')
    parser.add_argument('--scores-extra', help='more score folders, comma-separated, read after '
                                               'the main one (no new detectors)')
    parser.add_argument('--causal-sample', action='store_true',
                        help='timing-model source: features at the last sample at or before '
                             'each grid point')
    add_holdout_arg(parser)
    args = parser.parse_args()
    assert not (args.score_clip and args.source == 'timing_model'), \
        '--score-clip needs --source information_gain'
    assert not (args.holdout and args.source == 'timing_model'), \
        '--holdout needs --source information_gain'
    if args.fp_levels:
        _set_levels(tuple(float(x) for x in args.fp_levels.split(',')))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pids = participants(args)
    if args.stage == 'fit':
        for pid in pids:
            fit_subject(args, pid, out_dir)
    elif args.stage == 'summarize':
        summarize(args, pids, out_dir)
    else:
        summarize_actual(args, out_dir)


def fit_subject(args, pid, out_dir):
    path = out_dir / f'events_{pid}.csv'
    if path.exists():
        print(f'{pid}: cached')
        return
    scores = (timing_model_scores(args, pid) if args.source == 'timing_model'
              else slot_scores(args, pid))
    preps  = PREPS[args.dataset](args, pid, scores['t'])
    runs   = sorted(scores['t'])
    rng    = np.random.default_rng(SEED + zlib.crc32(str(pid).encode()))
    outer  = folds(runs, scores.get('held', set()))
    rows, thr_rows = [], []
    for det, per_run in scores['det'].items():
        if set(per_run) != {h for h, _ in outer}:
            raise ValueError(f'{pid} {det}: incomplete outer folds')
        for held, expected in outer:
            s_held, s_train = per_run[held]
            train = sorted(s_train)
            _check_scores(pid, det, held, train, expected, s_held, s_train, scores['t'])
            data  = {j: {'t': scores['t'][j], 'prep': preps[j][SELECT]} for j in train}
            t     = scores['t'][held]
            for fp in FP_LEVELS:
                th, tr_fp, tr_det = choose_threshold(s_train, data, train, fp)
                thr_rows.append({'pid': pid, 'held': held, 'detector': det, 'fp_target': fp,
                                 'threshold': th, 'train_fp_min': tr_fp, 'train_detect': tr_det,
                                 'timing_model_threshold': (scores.get('model_thr', {})
                                                            .get((det, held), np.nan))})
                trig = detect_events(t, s_held, th)
                rate = len(trig) / ((t[-1] - t[0]) / 60)
                rand = [random_events(rng, rate, t[0], t[-1]) for _ in range(N_RANDOM)]
                for win, (_, _, levels) in WINDOWS.items():
                    if fp not in levels:
                        continue
                    p = preps[held][win]
                    rows.append(_row(pid, held, det, fp, win, -1, score_events(trig, p)))
                    for rep, rt in enumerate(rand):
                        rows.append(_row(pid, held, f'Random ({det})', fp, win, rep,
                                         score_events(rt, p)))
        print(f'  {pid} {det}: done', flush=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    pd.DataFrame(thr_rows).to_csv(out_dir / f'thresholds_{pid}.csv', index=False)
    if 'clip' in scores:
        pd.DataFrame(scores['clip'], columns=CLIP_COLS).to_csv(out_dir / f'clip_{pid}.csv',
                                                               index=False)
    print(f'{pid}: done, test runs {"scored" if args.holdout == TEST else "untouched"}',
          flush=True)


def timing_model_scores(args, pid):
    # Cached timing-model held-out scores; training-run scores rebuilt with each fold's cached C.
    z     = np.load(Path(args.scores) / f'scores_{pid}.npz')
    thr   = pd.read_csv(Path(args.scores) / f'thresholds_{pid}.csv')
    units = load_runs(args.dataset, args.data_root, pid, args.events, args.labels,
                      args.causal_sample)
    runs  = sorted(units)
    for r in runs:
        assert np.array_equal(units[r]['t'], z[f't|{r}']), 'grid differs from the timing model'
    out = {'t': {r: z[f't|{r}'] for r in runs}, 'det': {d: {} for d in DETECTORS[args.dataset]}}
    for held in runs:
        train   = [r for r in runs if r != held]
        cleaner = load_cleaner(args.ica, pid, held)
        X = {r: timing.unit_features(units[r], cleaner, args.causal_sample) for r in runs}
        for det in DETECTORS[args.dataset]:
            row = thr[(thr['held'] == held) & (thr['model'] == det)]
            if f'{det}|{held}' not in z.files or row.empty:
                continue
            build = timing.model_builder(args.dataset, det, X[held].columns, timing.N_KNOTS)
            oof   = timing.oof_scores(units, X, train, build, float(row['c'].iloc[0]))
            out['det'][det][held] = (z[f'{det}|{held}'], oof)
            out.setdefault('model_thr', {})[(det, held)] = float(row['threshold'].iloc[0])
        print(f'  {pid} {held}: training scores rebuilt', flush=True)
    return out


def slot_scores(args, pid, key='det'):
    more   = args.scores_extra.split(',') if args.scores_extra else []
    arr    = load_scores([args.scores] + more + _extra_dirs(args), pid)
    runs   = sorted(int(k.split('|')[1]) for k in arr if k.startswith('t|'))
    outer  = folds(runs, {r for r in runs if f'holdout|{r}' in arr})
    mode   = main_mode(args)
    strict = mode == 'strict'
    out    = {'t': {r: arr[f't|{r}'] for r in runs}, 'det': {},
              'held': {r for r in runs if f'holdout|{r}' in arr}}
    names  = list(DETECTORS[args.dataset]) + [n for n in _extra_names(args)]
    clip   = [] if args.score_clip else None
    for det in names:
        per = {}
        for held, train in outer:
            src   = lambda m, r: (arr.get(f'blk|{m}|{key}|{held}|{r}') if strict
                                  else arr.get(f'{m}|{key}|{r}'))
            if det in STAGE2 or det.startswith('Time+'):
                models = STAGE2.get(det, ('Time', det[len('Time+'):]))
                if not all(f'{m}|{key}|{held}' in arr for m in models):
                    continue
                Z_tr, y_tr = stage2_train(arr, runs, held, key, models, mode)
                flags = None if clip is None else [m != 'Time' for m in models]
                fit = stage2_fit(Z_tr, y_tr, args.stage2_c, flags)
                score = lambda Z: np.where(np.isnan(Z).any(axis=1), NO_SCORE,
                                           stage2_logp(fit, np.nan_to_num(Z))[2])
                Z_h  = np.column_stack([arr[f'{m}|{key}|{held}'] for m in models])
                Z_rs = {r: np.column_stack([src(m, r) for m in models]) for r in train
                        if all(src(m, r) is not None for m in models)}
                s_held = score(Z_h)
                s_tr = {r: score(Z) for r, Z in Z_rs.items()}
                if clip is not None and s_tr:
                    clip += _clip_rows((pid, det, held, 'held', held), fit, Z_h, models)
                    for r, Z in Z_rs.items():
                        clip += _clip_rows((pid, det, held, 'train', r), fit, Z, models)
            else:
                if f'{det}|{key}|{held}' not in arr:
                    continue
                s_held = arr[f'{det}|{key}|{held}'].astype(float)
                s_tr = {r: np.nan_to_num(src(det, r).astype(float), nan=NO_SCORE) for r in train
                        if src(det, r) is not None}
            if s_tr:
                per[held] = (s_held, s_tr)
        out['det'][det] = per
    if clip is not None:
        out['clip'] = clip
    return out


def preps_way(args, pid, grids):
    ev = load_lifts(Path(args.data_root) / f'P{pid}', pid, args.labels or MAIN_LABELS,
                    args.holdout == TEST)
    return {r: {w: prep_windows(ev[ev['run'] == r], t, pre, post)
                for w, (pre, post, _) in WINDOWS.items()} for r, t in grids.items()}


def preps_thapa(args, pid, grids):
    ev_all = thapa.read_events(args.events, pid, args.labels, args.holdout == TEST)
    out = {}
    for (_, run), ev in ev_all.groupby(['ses', 'run']):
        if int(run) not in grids:
            continue
        ev = ev.sort_values('tone').reset_index(drop=True)
        t  = grids[int(run)]
        out[int(run)] = {w: thapa.prep_windows(ev, t, pre, post)
                         for w, (pre, post, _) in WINDOWS.items()}
    return out


def preps_kueper(args, pid, grids):
    out = {}
    for r in kueper.dev_sets(pd.read_csv(args.events), pid, args.holdout == TEST).itertuples():
        mk = kueper.read_markers(Path(args.data_root) / r.file)
        mv = kueper.movements(mk, 's22')
        t  = grids[int(r.set)]
        out[int(r.set)] = {w: kueper.prep_windows(mv, mk, t, pre, post)
                           for w, (pre, post, _) in WINDOWS.items()}
    return out


def summarize(args, pids, out_dir):
    ev = pd.concat([pd.read_csv(out_dir / f'events_{p}.csv') for p in pids], ignore_index=True)
    ev['leads'] = ev['leads'].fillna('')
    real = ev[ev['rep'] < 0]

    # Every cell over all runs of its participant, with finite counts.
    cells = ['pid', 'detector', 'fp_target', 'window']
    if real.duplicated(cells + ['run']).any():
        raise ValueError('duplicate detection fold')
    coverage = real.groupby(cells)['run'].agg(frozenset)
    expected = real.groupby('pid')['run'].agg(frozenset)
    if any(rs != expected.at[pid] for (pid, *_), rs in coverage.items()):
        raise ValueError('incomplete detection folds')
    if not np.isfinite(real[['n_trials', 'n_hit', 'n_fp', 'free_min']]).all().all():
        raise ValueError('invalid detection counts')
    agg = (real.groupby(['pid', 'detector', 'fp_target', 'window'])
               .agg(n_trials=('n_trials', 'sum'), n_hit=('n_hit', 'sum'), n_fp=('n_fp', 'sum'),
                    free_min=('free_min', 'sum'),
                    leads=('leads', lambda s: ';'.join(x for x in s if x)))
               .reset_index())
    agg['detect_pct']  = 100 * agg['n_hit'] / agg['n_trials']
    agg['fp_per_min']  = agg['n_fp'] / agg['free_min']
    agg['lead_med_ms'] = agg['leads'].map(
        lambda s: 1000 * np.median(np.array(s.split(';'), float)) if s else np.nan)
    rnd = ev[ev['rep'] >= 0]
    rnd = (rnd.groupby(['pid', 'detector', 'fp_target', 'window', 'rep'])
              .agg(n_trials=('n_trials', 'sum'), n_hit=('n_hit', 'sum'), n_fp=('n_fp', 'sum'),
                   free_min=('free_min', 'sum')).reset_index())
    rnd['detect_pct'] = 100 * rnd['n_hit'] / rnd['n_trials']
    rnd['fp_per_min'] = rnd['n_fp'] / rnd['free_min']
    rnd = (rnd.groupby(['pid', 'detector', 'fp_target', 'window'])[['detect_pct', 'fp_per_min']]
              .mean().reset_index())
    per_sub = pd.concat([agg.drop(columns='leads'), rnd], ignore_index=True)
    per_sub.to_csv(out_dir / 'operating_points.csv', index=False)

    group = (per_sub.groupby(['detector', 'fp_target', 'window'])
                    [['detect_pct', 'lead_med_ms', 'fp_per_min']].mean().reset_index())
    group.to_csv(out_dir / 'operating_points_group.csv', index=False)

    # Paired tests: detector minus detector, and detector minus its rate-matched random.
    tests = []
    for (fp, win), g in per_sub.groupby(['fp_target', 'window']):
        x = g.pivot(index='pid', columns='detector', values='detect_pct')
        pairs = [(a, b) for a, b in TESTS] + [(d, f'Random ({d})') for d in x.columns
                                              if not d.startswith('Random')]
        for a, b in pairs:
            if a in x and b in x:
                d = (x[a] - x[b]).dropna().to_numpy()
                lo, hi = boot_ci(d)
                tests.append({'fp_target': fp, 'window': win, 'test': f'{a} - {b}', 'n': len(d),
                              'mean': d.mean(), 'ci_low': lo, 'ci_high': hi,
                              'n_pos': int((d > 0).sum()), 'p': flip_p(d),
                              'prespecified': (win, fp) == TEST_AT and (a, b) in TESTS})
    tests = pd.DataFrame(tests)
    tests.to_csv(out_dir / 'tests.csv', index=False)
    thr = pd.concat([pd.read_csv(out_dir / f'thresholds_{p}.csv') for p in pids])
    thr.to_csv(out_dir / 'thresholds.csv', index=False)
    if args.score_clip:
        pd.concat([pd.read_csv(out_dir / f'clip_{p}.csv') for p in pids],
                  ignore_index=True).to_csv(out_dir / 'clip.csv', index=False)
    _plot(group, out_dir)
    with pd.option_context('display.width', 250, 'display.max_columns', 30,
                           'display.float_format', '{:.2f}'.format):
        main_g = group[~group['detector'].str.startswith('Random')]
        print(main_g.pivot_table(index=['window', 'fp_target'], columns='detector',
                                 values='detect_pct').to_string())
        print(main_g.pivot_table(index=['window', 'fp_target'], columns='detector',
                                 values='fp_per_min').to_string())
        print(tests[tests['prespecified']].to_string(index=False))


def summarize_actual(args, out_dir):
    # Per subject, detector, window and r: best detection with actual rate at most r. The
    # never-trigger point (origin) when none is within r, or when the best one detects nothing
    # yet has false alarms; missing for a curve with undefined rates.
    src = Path(args.from_dir) if args.from_dir else out_dir
    per = pd.read_csv(src / 'operating_points.csv')
    rnd = per[per['detector'].str.startswith('Random')].set_index(
        ['pid', 'detector', 'fp_target', 'window'])
    real = per[~per['detector'].str.startswith('Random')]
    rows = []
    for (pid, det, win), g in real.groupby(['pid', 'detector', 'window']):
        cols = ['n_trials', 'free_min', 'detect_pct', 'fp_per_min']
        valid = (np.isfinite(g[cols]).all().all() and (g['n_trials'] > 0).all()
                 and (g['free_min'] > 0).all())
        for r in ACTUAL_RATES:
            ok = g[g['fp_per_min'] <= r + 1e-12].sort_values(['detect_pct', 'fp_per_min'],
                                                             ascending=[False, True])
            row = {'pid': pid, 'detector': det, 'window': win, 'rate': r, 'origin': False,
                   'fp_target': np.nan, 'detect_pct': np.nan, 'fp_per_min': np.nan,
                   'lead_med_ms': np.nan, 'random_pct': np.nan}
            if valid and (ok.empty or (ok.iloc[0]['detect_pct'] == 0
                                       and ok.iloc[0]['fp_per_min'] > 0)):
                row.update(origin=True, detect_pct=0., fp_per_min=0., random_pct=0.)
            elif valid:
                b = ok.iloc[0]
                key = (pid, f'Random ({det})', b['fp_target'], win)
                row.update({'fp_target': b['fp_target'], 'detect_pct': b['detect_pct'],
                            'fp_per_min': b['fp_per_min'], 'lead_med_ms': b['lead_med_ms'],
                            'random_pct': (rnd.loc[key, 'detect_pct'] if key in rnd.index
                                           else np.nan)})
            rows.append(row)
    actual = pd.DataFrame(rows)
    actual.to_csv(out_dir / 'operating_points_actual.csv', index=False)
    group = (actual.groupby(['detector', 'window', 'rate'])
                   .agg(detect_pct=('detect_pct', 'mean'), random_pct=('random_pct', 'mean'),
                        fp_per_min=('fp_per_min', 'mean'), lead_med_ms=('lead_med_ms', 'mean'),
                        n=('detect_pct', 'count'), n_subjects=('pid', 'nunique'))
                   .reset_index())
    group.to_csv(out_dir / 'operating_points_actual_group.csv', index=False)

    # Paired tests on subjects present in both cells.
    tests = []
    for (win, r), g in actual.groupby(['window', 'rate']):
        x = g.pivot(index='pid', columns='detector', values='detect_pct')
        xr = g.pivot(index='pid', columns='detector', values='random_pct')
        pairs = [(a, b, x[a], x[b]) for a, b in TESTS if a in x and b in x]
        pairs += [(d, f'Random ({d})', x[d], xr[d]) for d in x.columns]
        for a, b, xa, xb in pairs:
            d = (xa - xb).dropna().to_numpy()
            if len(d) == 0:
                continue
            lo, hi = boot_ci(d)
            tests.append({'window': win, 'rate': r, 'test': f'{a} - {b}', 'n': len(d),
                          'mean': d.mean(), 'ci_low': lo, 'ci_high': hi,
                          'n_pos': int((d > 0).sum()), 'p': flip_p(d),
                          'prespecified': (win, r) == TEST_AT and (a, b) in TESTS})
    tests = pd.DataFrame(tests)
    tests.to_csv(out_dir / 'tests_actual.csv', index=False)

    # Nominal against actual false-alarm rate.
    nom = (real.assign(diff=real['fp_per_min'] - real['fp_target'])
               .groupby(['detector', 'window', 'fp_target'])
               .agg(actual_mean=('fp_per_min', 'mean'), actual_median=('fp_per_min', 'median'),
                    diff_mean=('diff', 'mean')).reset_index())
    nom.to_csv(out_dir / 'nominal_vs_actual.csv', index=False)
    _plot_actual(real, group, out_dir)
    with pd.option_context('display.width', 250, 'display.max_columns', 30,
                           'display.float_format', '{:.2f}'.format):
        print(group.pivot_table(index=['window', 'rate'], columns='detector',
                                values='detect_pct').to_string())
        print(group.pivot_table(index=['window', 'rate'], columns='detector',
                                values='n').to_string())
        print(tests[tests['prespecified']].to_string(index=False))


def _row(pid, run, det, fp, win, rep, r):
    return {'pid': pid, 'run': run, 'detector': det, 'fp_target': fp, 'window': win, 'rep': rep,
            'n_trials': r['n_trials'], 'n_hit': r['n_hit'], 'n_fp': r['n_fp'],
            'free_min': r['free_min'],
            'leads': ';'.join(f'{x:.4f}' for x in r['leads']) if rep < 0 else ''}


def _check_scores(pid, det, held, train, expected, s_held, s_train, grids):
    # All training runs of the fold, each scored on its whole grid; never a fold left out.
    if train != expected:
        raise ValueError(f'{pid} {det} {held}: incomplete training folds')
    for j, s in [(held, s_held), *s_train.items()]:
        if len(s) != len(grids[j]) or not np.isfinite(s).all() or not np.any(s != NO_SCORE):
            raise ValueError(f'{pid} {det} {held}: missing scores on {j}')


def _clip_rows(info, fit, Z, models):
    return [info + (models[j], n, n_lo, n_hi, n_lo / n if n else np.nan, n_hi / n if n else np.nan,
                    lo, hi)
            for j, n, n_lo, n_hi, lo, hi in clip_counts(fit, Z)]


def _extra_dirs(args):
    return [x.split('=')[1] for x in args.extra.split(',')] if args.extra else []


def _extra_names(args):
    names = []
    for x in (args.extra.split(',') if args.extra else []):
        tag = x.split('=')[0]
        names += [tag] if args.extra_alone else [tag, f'Time+{tag}']
    return names


def _plot_actual(real, group, out_dir):
    dets  = sorted(real['detector'].unique())
    color = {d: f'C{i}' for i, d in enumerate(dets)}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, win in zip(axes[:2], ('end+0.00', 'end+0.15')):
        for d in dets:
            pts = real[(real['detector'] == d) & (real['window'] == win)]
            ax.scatter(pts['fp_per_min'].clip(lower=0.02), pts['detect_pct'], s=6, alpha=0.3,
                       color=color[d])
            g = group[(group['detector'] == d) & (group['window'] == win)].sort_values('rate')
            ax.plot(g['rate'], g['detect_pct'], marker='o', color=color[d], label=d)
        ax.set_xscale('log')
        ax.set_xlabel('Actual false alarms per min (points: subject operating points)')
        ax.set_ylabel('Detection rate (%)')
        ax.set_title(f'Hit window [-1.0, {win[3:]}] s; lines: best at actual rate <= r')
    ax = axes[2]
    for d in dets:
        g = group[(group['detector'] == d) & (group['rate'] == 1.0)
                  & group['window'].str.startswith('end')]
        g = g.assign(e=g['window'].str[3:].astype(float)).sort_values('e')
        ax.plot(g['e'], g['detect_pct'], marker='o', color=color[d], label=d, ms=4)
        for lit, (pre, post, _) in LIT_WINDOWS.items():
            p = group[(group['detector'] == d) & (group['rate'] == 1.0) & (group['window'] == lit)]
            ax.scatter([post] * len(p), p['detect_pct'], marker='*', s=90, color=color[d],
                       edgecolor='k', linewidth=0.5)
    ax.set_xlabel('Hit-window end relative to onset (s)')
    ax.set_ylabel('Detection rate (%)')
    ax.set_title('Actual rate <= 1 per min (stars: literature windows)')
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / 'detection_curves_actual.png', dpi=120)
    plt.close(fig)


def _set_levels(levels):
    # Every window at every nominal budget.
    global FP_LEVELS, WINDOWS, LIT_WINDOWS
    FP_LEVELS   = levels
    LIT_WINDOWS = {k: (pre, post, levels) for k, (pre, post, _) in LIT_WINDOWS.items()}
    WINDOWS     = {**{f'end{e:+.2f}': (WIN_START, e, levels) for e in WIN_ENDS}, **LIT_WINDOWS}


def _plot(group, out_dir):
    dets  = [d for d in group['detector'].unique() if not d.startswith('Random')]
    color = {d: f'C{i}' for i, d in enumerate(dets)}
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, win in zip(axes[0], ('end+0.00', 'end+0.15')):
        for d in dets:
            for name, ls in ((d, '-'), (f'Random ({d})', ':')):
                g = group[(group['detector'] == name) & (group['window'] == win)]
                g = g.sort_values('fp_target')
                ax.plot(g['fp_target'], g['detect_pct'], ls, marker='o' if ls == '-' else None,
                        color=color[d], label=name if ls == '-' else None, ms=4)
        ax.set_xscale('log')
        ax.set_xlabel('False-alarm budget (per min)')
        ax.set_ylabel('Detection rate (%)')
        ax.set_title(f'Hit window [-1.0, {win[3:]}] s')
    for ax, fp in zip(axes[1], (1.0, 2.0)):
        for d in dets:
            g = group[(group['detector'] == d) & (group['fp_target'] == fp)
                      & group['window'].str.startswith('end')]
            g = g.assign(e=g['window'].str[3:].astype(float)).sort_values('e')
            ax.plot(g['e'], g['detect_pct'], marker='o', color=color[d], label=d, ms=4)
            for lit, (pre, post, levels) in LIT_WINDOWS.items():
                if fp in levels:
                    p = group[(group['detector'] == d) & (group['fp_target'] == fp)
                              & (group['window'] == lit)]
                    ax.scatter([post], p['detect_pct'], marker='*', s=90, color=color[d],
                               edgecolor='k', linewidth=0.5)
        ax.set_xlabel('Hit-window end relative to onset (s)')
        ax.set_ylabel('Detection rate (%)')
        ax.set_title(f'{fp:g} false alarms per min (stars: literature windows)')
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / 'detection_curves.png', dpi=120)
    plt.close(fig)


# Hit-window preparation per dataset.
PREPS = {'way': preps_way, 'thapa': preps_thapa, 'kueper': preps_kueper}


if __name__ == '__main__':
    main()

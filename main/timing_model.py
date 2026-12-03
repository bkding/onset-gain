import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from reach_or_cue.cli import participants
from reach_or_cue.config import MAIN_WINDOW, TARGET_FP
from reach_or_cue.evaluation import C_GRID
from reach_or_cue.ica import load_cleaner
from reach_or_cue.online import choose_threshold, detect_events, score_events, sign_flip_p
from reach_or_cue.timing import (LOADERS, MODELS, N_KNOTS, THAPA_RESTS, make_timing_model,
                                 model_builder, oof_scores, train_windows, unit_features,
                                 unit_windows)

# Models fitted per dataset.
DATASET_MODELS = {'way':    tuple(MODELS),
                  'thapa':  ('Time', 'EEG', 'Time+EEG', 'Time+EEG-offset'),
                  'kueper': ('Time', 'EEG', 'Time+EEG', 'Time+EEG-offset')}

# Single-feature references: name -> (column, fitted with logistic regression).
REFERENCES = {'way':    {'Cue (LED on)': ('tf_led_on', False)},
              'thapa':  {'Cue (tone on)': ('tf_cue', False),
                         'Time since tone': ('tf_tone', True)},
              'kueper': {'Time since last movement': ('tf_push', True)}}

# Operating curves.
CURVE_QUANTILES = 1 - np.logspace(np.log10(2e-5), np.log10(0.6), 90)


def main():
    parser = argparse.ArgumentParser(description='Window-level timing model and incremental AUC '
                                                 'of EEG (and EMG) over task timing, with the '
                                                 'timing models also run as pseudo-online '
                                                 'detectors.')
    parser.add_argument('dataset', choices=('way', 'thapa', 'kueper'))
    parser.add_argument('data_root')
    parser.add_argument('--events', help='Thapa events folder or Kueper split.csv')
    parser.add_argument('--participants')
    parser.add_argument('--out', default='timing_out')
    parser.add_argument('--stage', choices=('fit', 'summarize'), default='fit')
    parser.add_argument('--knots', type=int, default=N_KNOTS)
    parser.add_argument('--models', help='comma-separated subset of models')
    parser.add_argument('--no-score', action='store_true', help='window level only')
    parser.add_argument('--labels', default=None,
                        help='way: audit or audit_bk; thapa: dataset or audit')
    parser.add_argument('--ica', help='folder holding cleaner_<pid>_<run>.npz')
    parser.add_argument('--target-fp', type=float, default=TARGET_FP)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    models = (tuple(args.models.split(',')) if args.models else DATASET_MODELS[args.dataset])
    pids   = participants(args)
    if args.stage == 'fit':
        for pid in pids:
            fit_participant(args, pid, models, out_dir)
    else:
        summarize(args.dataset, pids, models, out_dir)


def fit_participant(args, pid, models, out_dir):
    if (out_dir / f'folds_{pid}.csv').exists():
        print(f'{pid}: cached')
        return
    units = LOADERS[args.dataset](args, pid)
    runs  = sorted(units)
    refs  = REFERENCES[args.dataset]
    score = not args.no_score
    print(f'{pid}: loaded runs {runs}', flush=True)

    fold_rows, extra_rows, thr_rows, arrays = [], [], [], {}
    for held in runs:
        train_runs = [r for r in runs if r != held]
        cleaner    = load_cleaner(args.ica, pid, held)
        X = {r: unit_features(units[r], cleaner) for r in runs}
        W_tr = train_windows(units, X, train_runs)
        W_va = unit_windows(units[held], X[held])
        if W_va['label'].nunique() < 2 or W_tr['label'].nunique() < 2:
            continue
        base = {'pid': pid, 'held': held, 'n_pos': int(W_va['label'].sum()),
                'n_rest': int((W_va['label'] == 0).sum()),
                'inner': 'runs' if len(train_runs) >= 2 else 'blocks'}

        # Window-level AUC, C chosen on inner groups; offset models keep the time model's C.
        c_time = None
        for name in models:
            build = model_builder(args.dataset, name, X[held].columns, args.knots, c_time)
            c, inner_auc = _select_c(W_tr, build)
            if name == 'Time':
                c_time = c
            model = build(c).fit(W_tr, W_tr['label'])
            auc   = roc_auc_score(W_va['label'], model.predict_proba(W_va)[:, 1])
            fold_rows.append({**base, 'model': name, 'auc': auc, 'c_chosen': c,
                              'inner_auc': inner_auc})

            # Continuous scores and a threshold for the target false-alarm rate.
            if score:
                arrays[f'{name}|{held}'] = model.predict_proba(X[held])[:, 1]
                oof = oof_scores(units, X, train_runs, build, c)
                data = {r: {'t': units[r]['t'], 'prep': units[r]['preps'][MAIN_WINDOW]}
                        for r in train_runs}
                thr, fp, det = choose_threshold(oof, data, train_runs, args.target_fp)
                thr_rows.append({'pid': pid, 'held': held, 'model': name, 'c': c,
                                 'threshold': thr, 'train_fp_min': fp, 'train_detect': det})

        # Single-feature references.
        if cleaner is None and args.knots == N_KNOTS:
            for name, (col, fitted) in refs.items():
                if fitted:
                    build = lambda c, col=col: make_timing_model(c, (), (col,))
                    c, inner_auc = _select_c(W_tr, build)
                    s = build(c).fit(W_tr, W_tr['label']).predict_proba(W_va)[:, 1]
                else:
                    c, inner_auc, s = np.nan, np.nan, W_va[col].to_numpy()
                fold_rows.append({**base, 'model': name, 'auc': roc_auc_score(W_va['label'], s),
                                  'c_chosen': c, 'inner_auc': inner_auc})
            if args.dataset == 'thapa':
                extra_rows += _thapa_rests(units, X, held, train_runs, pid)
        print(f'  {pid} {held}: done', flush=True)

    pd.DataFrame(fold_rows).to_csv(out_dir / f'folds_{pid}.csv', index=False)
    if extra_rows:
        pd.DataFrame(extra_rows).to_csv(out_dir / f'rests_{pid}.csv', index=False)
    if score:
        for r in runs:
            arrays[f't|{r}'] = units[r]['t']
        np.savez_compressed(out_dir / f'scores_{pid}.npz', **arrays)
        pd.DataFrame(thr_rows).to_csv(out_dir / f'thresholds_{pid}.csv', index=False)
        _evaluate(args.dataset, pid, units, arrays, pd.DataFrame(thr_rows), models, out_dir)
    print(f'{pid}: done, test runs untouched', flush=True)


def summarize(dataset, pids, models, out_dir):
    folds = pd.concat([pd.read_csv(out_dir / f'folds_{p}.csv') for p in pids], ignore_index=True)
    folds.to_csv(out_dir / 'folds.csv', index=False)
    subj = folds.groupby(['pid', 'model'])['auc'].mean().unstack('model')
    subj.to_csv(out_dir / 'subject_auc.csv')

    # Incremental AUC and reference checks, sign-flip tests across participants.
    pairs = [('Time+EEG', 'Time'), ('Time+EEG', 'EEG'), ('Time', 'EEG'),
             ('Time+EMG', 'Time'), ('Time+EEG+EMG', 'Time'), ('Time+EEG+EMG', 'Time+EMG'),
             ('Time+EEG+EMG', 'Time+EEG'), ('Time+EEG-offset', 'Time'),
             ('Time+EMG-offset', 'Time'), ('Time+EEG+EMG-offset', 'Time'),
             ('Time+EEG+EMG-offset', 'Time+EMG-offset')]
    pairs += [('Time', ref) for ref in REFERENCES[dataset]]
    tests = []
    for a, b in pairs:
        if a in subj and b in subj:
            tests.append(_test(subj[a] - subj[b], f'{a} - {b}'))
    tests = pd.DataFrame(tests)
    tests.to_csv(out_dir / 'tests_auc.csv', index=False)
    edge = (folds[folds['c_chosen'].notna()]
            .assign(edge=lambda d: d['c_chosen'].isin([C_GRID[0], C_GRID[-1]]))
            .groupby('model')['edge'].agg(['sum', 'size']))
    edge.to_csv(out_dir / 'c_grid_edges.csv')
    gap = (folds.assign(gap=folds['inner_auc'] - folds['auc'])
                .groupby('model')['gap'].describe())

    # Thapa: single-feature table under three rests.
    rests = None
    if dataset == 'thapa' and all((out_dir / f'rests_{p}.csv').exists() for p in pids):
        rests = pd.concat([pd.read_csv(out_dir / f'rests_{p}.csv') for p in pids])
        rests = rests.groupby(['pid', 'rest', 'model'])['auc'].mean().unstack(['rest', 'model'])
        rests.to_csv(out_dir / 'thapa_rests_subject_auc.csv')

    # Event level.
    per_sub = None
    if all((out_dir / f'events_{p}.csv').exists() for p in pids):
        per_sub = _operating_points(pd.concat([pd.read_csv(out_dir / f'events_{p}.csv')
                                               for p in pids], ignore_index=True))
        per_sub.to_csv(out_dir / 'operating_points.csv', index=False)
        group = per_sub.groupby(['window', 'detector'])[['detect_pct', 'lead_med_ms',
                                                        'fp_per_min']].agg(['mean', 'min', 'max'])
        group.to_csv(out_dir / 'operating_points_group.csv')
        ev_tests = []
        for win, g in per_sub.groupby('window'):
            for a, b in pairs[:11]:
                for col in ('detect_pct', 'lead_med_ms', 'fp_per_min'):
                    x = g.pivot(index='pid', columns='detector', values=col)
                    if a in x and b in x:
                        ev_tests.append({'window': win, 'quantity': col,
                                         **_test(x[a] - x[b], f'{a} - {b}')})
        pd.DataFrame(ev_tests).to_csv(out_dir / 'tests_events.csv', index=False)
        curves = pd.concat([pd.read_csv(out_dir / f'curves_{p}.csv') for p in pids])
        points = []
        for (pid, model), g in curves.groupby(['pid', 'model']):
            for fp in (0.5, 1.0, 2.0, 5.0):
                ok = g[g['fp_per_min'] <= fp]
                points.append({'pid': pid, 'model': model, 'fp_per_min': fp,
                               'detect_pct': ok['detect_pct'].max() if len(ok) else 0.0})
        pd.DataFrame(points).to_csv(out_dir / 'curve_points.csv', index=False)
        thr = pd.concat([pd.read_csv(out_dir / f'thresholds_{p}.csv') for p in pids])
        thr.to_csv(out_dir / 'thresholds.csv', index=False)

    with pd.option_context('display.width', 250, 'display.max_columns', 40,
                           'display.float_format', '{:.3f}'.format):
        print(subj.to_string())
        print(subj.mean().to_string())
        print(tests.to_string(index=False))
        print(edge.to_string())
        print(gap.to_string())
        if rests is not None:
            print(rests.mean().unstack('model').to_string())
        if per_sub is not None:
            print(group.to_string())
            print(pd.DataFrame(ev_tests).to_string(index=False))
            print(pd.DataFrame(points).groupby(['model', 'fp_per_min'])['detect_pct'].mean()
                    .unstack().to_string())
            print(thr.groupby('model')[['train_fp_min', 'train_detect']].mean().to_string())


def _select_c(W, build):
    scores = []
    for c in C_GRID:
        aucs = []
        for g in sorted(W['grp'].unique()):
            fit, val = W[W['grp'] != g], W[W['grp'] == g]
            if val['label'].nunique() < 2 or fit['label'].nunique() < 2:
                continue
            m = build(c).fit(fit, fit['label'])
            aucs.append(roc_auc_score(val['label'], m.predict_proba(val)[:, 1]))
        scores.append(np.mean(aucs) if aucs else np.nan)
    k = int(np.nanargmax(scores))
    return C_GRID[k], float(scores[k])


def _thapa_rests(units, X, held, train_runs, pid):
    # Cue state and time since the start tone as single features under each rest.
    rows = []
    for rest in THAPA_RESTS:
        W_va = unit_windows(units[held], X[held], units[held]['rest_labels'][rest])
        W_tr = train_windows(units, X, train_runs, rest)
        if W_va['label'].nunique() < 2 or W_tr['label'].nunique() < 2:
            continue
        build = lambda c: make_timing_model(c, (), ('tf_tone',))
        c, _  = _select_c(W_tr, build)
        s     = build(c).fit(W_tr, W_tr['label']).predict_proba(W_va)[:, 1]
        rows.append({'pid': pid, 'held': held, 'rest': rest, 'model': 'Time since tone',
                     'auc': roc_auc_score(W_va['label'], s), 'c_chosen': c})
        rows.append({'pid': pid, 'held': held, 'rest': rest, 'model': 'Cue (tone on)',
                     'auc': roc_auc_score(W_va['label'], W_va['tf_cue']), 'c_chosen': np.nan})
    return rows


def _evaluate(dataset, pid, units, arrays, thr, models, out_dir):
    ev_rows, curve_rows = [], []
    runs = sorted(units)
    for name in models:
        for run in runs:
            if f'{name}|{run}' not in arrays:
                continue
            t  = units[run]['t']
            th = float(thr.loc[(thr['held'] == run) & (thr['model'] == name), 'threshold'].iloc[0])
            trig = detect_events(t, arrays[f'{name}|{run}'], th)
            for win, p in units[run]['preps'].items():
                r = score_events(trig, p)
                ev_rows.append({'pid': pid, 'run': run, 'detector': name, 'window': win,
                                'n_trials': r['n_trials'], 'n_hit': r['n_hit'], 'n_fp': r['n_fp'],
                                'n_motion': r['n_motion'], 'free_min': r['free_min'],
                                'leads': ';'.join(f'{x:.4f}' for x in r['leads'])})

        # Operating curve, one threshold shared across runs, window B.
        held = [r for r in runs if f'{name}|{r}' in arrays]
        if not held:
            continue
        allscores = np.concatenate([arrays[f'{name}|{r}'] for r in held])
        for th in np.unique(np.quantile(allscores, CURVE_QUANTILES))[::-1]:
            res = [score_events(detect_events(units[r]['t'], arrays[f'{name}|{r}'], th),
                                units[r]['preps'][MAIN_WINDOW]) for r in held]
            n_hit, n_tr = sum(x['n_hit'] for x in res), sum(x['n_trials'] for x in res)
            n_fp, free  = sum(x['n_fp'] for x in res), sum(x['free_min'] for x in res)
            curve_rows.append({'pid': pid, 'model': name, 'threshold': th,
                               'detect_pct': 100 * n_hit / max(n_tr, 1), 'fp_per_min': n_fp / free})
    pd.DataFrame(ev_rows).to_csv(out_dir / f'events_{pid}.csv', index=False)
    pd.DataFrame(curve_rows).to_csv(out_dir / f'curves_{pid}.csv', index=False)


def _operating_points(ev):
    ev['leads'] = ev['leads'].fillna('')
    agg = (ev.groupby(['pid', 'detector', 'window'])
             .agg(n_trials=('n_trials', 'sum'), n_hit=('n_hit', 'sum'), n_fp=('n_fp', 'sum'),
                  free_min=('free_min', 'sum'), n_motion=('n_motion', 'sum'),
                  leads=('leads', lambda s: ';'.join(x for x in s if x)))
             .reset_index())
    agg['lead_med_ms'] = agg['leads'].map(
        lambda s: 1000 * np.median(np.array(s.split(';'), float)) if s else np.nan)
    agg['detect_pct']       = 100 * agg['n_hit'] / agg['n_trials']
    agg['fp_per_min']       = agg['n_fp'] / agg['free_min']
    agg['motion_per_trial'] = agg['n_motion'] / agg['n_trials']
    return agg.drop(columns='leads')


def _test(d, label):
    d = d.dropna().to_numpy()
    return {'test': label, 'n': len(d), 'mean': d.mean() if len(d) else np.nan,
            'n_above': int((d > 0).sum()), 'p_two_sided': _flip_p(d)}


def _flip_p(d, n=200000, seed=0):
    if len(d) == 0:
        return np.nan
    if len(d) <= 16:
        return sign_flip_p(d)
    rng   = np.random.default_rng(seed)
    signs = rng.choice((-1, 1), size=(n, len(d)))
    return float(np.mean(np.abs((signs * d).mean(axis=1)) >= abs(d.mean()) - 1e-12))


if __name__ == '__main__':
    main()

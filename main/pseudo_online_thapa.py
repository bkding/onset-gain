import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from reach_or_cue.config import BLOCK_GAP, MAIN_WINDOW, N_BLOCKS, TARGET_FP, WINDOWS
from reach_or_cue.evaluation import make_model
from reach_or_cue.features import eeg_features
from reach_or_cue.online import (N_RANDOM, choose_threshold, detect_events, first_triggers,
                                 fit_score, random_events, score_all, score_events, sign_flip_p,
                                 timer_delay)
from reach_or_cue.ica import clean, load_cleaner
from reach_or_cue.thapa import audit_labels, eog_features, label_times, load_run, prep_windows

# Detectors and training rest.
FSETS      = ('EEG', 'EOG')
PREFIX     = {'EEG': 'eeg_', 'EOG': 'eog_'}
TRAIN_REST = 'pre'

# Cue references.
SEARCH     = 6.0                                       # s, first trigger after the start tone
TIMER_GRID = np.round(np.arange(0.0, 8.0001, 0.01), 4) # s

# Operating curves.
CURVE_QUANTILES = 1 - np.logspace(np.log10(2e-5), np.log10(0.6), 90)
FP_POINTS       = (1.0, 2.0, 5.0) # per min

# Control: cup returns left unmasked.
NO_RETURN = 'B, returns unmasked'

# Random seed.
SEED = 0

# Paired comparisons: a - b.
PAIRS = (('Cue timer', 'EEG'), ('Cue timer', 'EOG'), ('EEG', 'EOG'),
         ('EEG', 'Random (EEG rate)'), ('EOG', 'Random (EOG rate)'))


def main():
    parser = argparse.ArgumentParser(description='Thapa dev runs: pseudo-online EEG and EOG-only '
                                                 'detectors, cue timer and rate-matched random '
                                                 'references.')
    parser.add_argument('data_root', help='extracted BIDS folder')
    parser.add_argument('events_dir', help='folder holding events_sub##.csv')
    parser.add_argument('baseline_dir', help='folder holding folds_sub##.csv')
    parser.add_argument('--subjects', default=','.join(str(s) for s in range(1, 24)))
    parser.add_argument('--out', default='thapa_online_out')
    parser.add_argument('--stage', choices=('score', 'evaluate', 'summarize'), default='score')
    parser.add_argument('--target-fp', type=float, default=TARGET_FP, help='false alarms per min')
    parser.add_argument('--exclude-manual', action='store_true')
    parser.add_argument('--labels', choices=('dataset', 'audit'), default='dataset')
    parser.add_argument('--ica', help='folder holding fold-wise cleaner_<sub>_<run>.npz')
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    subs = [int(s) for s in args.subjects.split(',')]
    for sub in subs:
        if args.stage == 'score':
            score_subject(Path(args.data_root), Path(args.events_dir), Path(args.baseline_dir),
                          sub, out_dir, args.target_fp, args.exclude_manual, args.labels,
                          args.ica)
        elif args.stage == 'evaluate':
            evaluate_subject(sub, out_dir)
    if args.stage == 'summarize':
        summarize(subs, out_dir, args.target_fp)


def score_subject(root, events_dir, baseline_dir, sub, out_dir, target_fp, exclude_manual,
                  labels='dataset', ica=None):
    if (out_dir / f'scores_P{sub}.npz').exists():
        print(f'sub-{sub:02d}: scores cached')
        return
    ev_all  = pd.read_csv(events_dir / f'events_sub{sub:02d}.csv')
    if labels == 'audit':
        ev_all = audit_labels(ev_all)
    fsets   = FSETS
    c_table = pd.read_csv(baseline_dir / f'folds_sub{sub:02d}.csv')
    c_table = c_table[c_table['rest'] == TRAIN_REST]

    # Full-grid features and training labels.
    data, lifts = {}, []
    for (ses, run), ev in ev_all.groupby(['ses', 'run']):
        ev   = ev.sort_values('tone').reset_index(drop=True)
        keep = ~ev['manual'] if exclude_manual else None
        d    = load_run(root, sub, ses, run)
        t, label = label_times(d['duration'], ev, TRAIN_REST, keep)
        X = pd.concat([eeg_features(d['eeg'], t), eog_features(d['eog'], t)], axis=1)
        data[run] = {'t': t, 'label': label, 'X': X,
                     'prep': prep_windows(ev, t, *WINDOWS[MAIN_WINDOW], keep)}
        if ica is not None:
            data[run].update(eeg=d['eeg'], eog=d['eog'])
        use = ev['valid'] if keep is None else ev['valid'] & keep
        lifts.append(ev.assign(led_on=ev['tone'], hand_start=ev['onset'].where(use),
                               hand_stop=ev['end'], used=use))
    lifts = pd.concat(lifts, ignore_index=True)
    lifts['rt'] = lifts['hand_start'] - lifts['led_on']
    runs = sorted(data)

    # Nested leave-one-run-out scores and thresholds.
    arrays, rows = {}, []
    for held in runs:
        train_runs = [r for r in runs if r != held]
        if ica is not None:
            data = _clean_fold(data, load_cleaner(ica, sub, held))
        for fset in fsets:
            cols = [c for c in data[held]['X'].columns if c.startswith(PREFIX[fset])]
            hit  = c_table.loc[(c_table['held_run'] == held) & (c_table['features'] == fset),
                               'c_chosen']
            c    = float(hit.iloc[0]) if len(hit) else float(
                c_table.loc[c_table['features'] == fset, 'c_chosen'].median())
            arrays[f'{fset}|{held}'], n_iter = fit_score(data, train_runs, held, cols, c)
            if len(train_runs) >= 2:
                oof = {j: fit_score(data, [r for r in train_runs if r != j], j, cols, c)[0]
                       for j in train_runs}
            else:
                oof = {j: _block_scores(data[j], cols, c) for j in train_runs}
            thr, fp, det = choose_threshold(oof, data, train_runs, target_fp)
            rows.append({'pid': sub, 'held': held, 'features': fset, 'c': c, 'threshold': thr,
                         'train_fp_min': fp, 'train_detect': det, 'n_iter': n_iter,
                         'inner': 'runs' if len(train_runs) >= 2 else 'blocks'})
        print(f'  sub-{sub:02d} run-{held:04d} scored', flush=True)
    for run in runs:
        arrays[f't|{run}'] = data[run]['t']
    np.savez_compressed(out_dir / f'scores_P{sub}.npz', **arrays)
    pd.DataFrame(rows).to_csv(out_dir / f'thresholds_P{sub}.csv', index=False)
    lifts.to_csv(out_dir / f'lifts_P{sub}.csv', index=False)
    print(f'sub-{sub:02d}: scored dev runs {runs}', flush=True)


def evaluate_subject(sub, out_dir):
    if (out_dir / f'curves_P{sub}.csv').exists():
        print(f'sub-{sub:02d}: evaluation cached')
        return
    rng    = np.random.default_rng(SEED + sub)
    scores = np.load(out_dir / f'scores_P{sub}.npz')
    thr    = pd.read_csv(out_dir / f'thresholds_P{sub}.csv')
    lifts  = pd.read_csv(out_dir / f'lifts_P{sub}.csv')
    runs   = sorted(int(k.split('|')[1]) for k in scores.files if k.startswith('t|'))
    keep   = lifts['used'] | ~lifts['valid']
    fsets  = [f for f in FSETS if f in set(thr['features'])]

    ev_rows, trial_rows, curve_rows, delays = [], [], [], []
    preps = {}
    for run in runs:
        t  = scores[f't|{run}']
        ev = lifts[lifts['run'] == run].reset_index(drop=True)
        k  = keep[lifts['run'] == run].reset_index(drop=True)
        preps[run] = {name: prep_windows(ev, t, *w, k) for name, w in WINDOWS.items()}
        preps[run][NO_RETURN] = prep_windows(ev, t, *WINDOWS[MAIN_WINDOW], k, returns=False)
        for fset in fsets:
            th   = float(thr.loc[(thr['held'] == run) & (thr['features'] == fset),
                                 'threshold'].iloc[0])
            trig = detect_events(t, scores[f'{fset}|{run}'], th)
            ev_rows += score_all(sub, run, fset, trig, preps[run])
            trial_rows += first_triggers(sub, run, fset, trig, ev, SEARCH)
            rate = len(trig) / ((t[-1] - t[0]) / 60)
            for rep in range(N_RANDOM):
                ev_rows += score_all(sub, run, f'Random ({fset} rate)',
                                     random_events(rng, rate, t[0], t[-1]), preps[run], rep)

        # Cue timer, delay chosen on the other dev runs.
        train = lifts[lifts['run'] != run]
        for name, (pre, post) in WINDOWS.items():
            d    = timer_delay(train, pre, post, grid=TIMER_GRID)
            trig = np.sort(ev['led_on'].dropna().to_numpy() + d)
            ev_rows += [r for r in score_all(sub, run, 'Cue timer', trig, preps[run])
                        if r['window'] == name]
            delays.append({'pid': sub, 'run': run, 'window': name, 'd': d})

    # Operating curves, one threshold shared across runs.
    for fset in fsets:
        s    = {r: scores[f'{fset}|{r}'] for r in runs}
        thrs = np.unique(np.quantile(np.concatenate(list(s.values())), CURVE_QUANTILES))[::-1]
        for th in thrs:
            res = [score_events(detect_events(scores[f't|{r}'], s[r], th), preps[r][MAIN_WINDOW])
                   for r in runs]
            n_hit, n_tr = sum(x['n_hit'] for x in res), sum(x['n_trials'] for x in res)
            n_fp, free  = sum(x['n_fp'] for x in res), sum(x['free_min'] for x in res)
            curve_rows.append({'pid': sub, 'features': fset, 'threshold': th,
                               'detect_pct': 100 * n_hit / max(n_tr, 1),
                               'fp_per_min': n_fp / free})
    pd.DataFrame(ev_rows).to_csv(out_dir / f'events_P{sub}.csv', index=False)
    pd.DataFrame(trial_rows).to_csv(out_dir / f'slope_trials_P{sub}.csv', index=False)
    pd.DataFrame(delays).to_csv(out_dir / f'timer_delays_P{sub}.csv', index=False)
    pd.DataFrame(curve_rows).to_csv(out_dir / f'curves_P{sub}.csv', index=False)
    print(f'sub-{sub:02d}: evaluated', flush=True)


def summarize(subs, out_dir, target_fp):
    ev = pd.concat([pd.read_csv(out_dir / f'events_P{s}.csv') for s in subs], ignore_index=True)
    ev['leads'] = ev['leads'].fillna('')
    agg = (ev.groupby(['pid', 'detector', 'window', 'rep'])
             .agg(n_trials=('n_trials', 'sum'), n_hit=('n_hit', 'sum'), n_fp=('n_fp', 'sum'),
                  free_min=('free_min', 'sum'), n_motion=('n_motion', 'sum'),
                  leads=('leads', lambda s: ';'.join(x for x in s if x)))
             .reset_index())
    agg['lead_med_ms'] = agg['leads'].map(
        lambda s: 1000 * np.median(np.array(s.split(';'), float)) if s else np.nan)
    agg['detect_pct']       = 100 * agg['n_hit'] / agg['n_trials']
    agg['fp_per_min']       = agg['n_fp'] / agg['free_min']
    agg['motion_per_trial'] = agg['n_motion'] / agg['n_trials']
    cols    = ['detect_pct', 'lead_med_ms', 'fp_per_min', 'motion_per_trial']
    per_sub = agg.groupby(['pid', 'detector', 'window'])[cols].mean().reset_index()
    per_sub.to_csv(out_dir / 'operating_points.csv', index=False)
    group = per_sub.groupby(['window', 'detector'])[cols].agg(['mean', 'min', 'max'])
    group.to_csv(out_dir / 'operating_points_group.csv')
    delays = pd.concat([pd.read_csv(out_dir / f'timer_delays_P{s}.csv') for s in subs])
    delays.groupby('window')['d'].describe().to_csv(out_dir / 'timer_delays.csv')
    thr = pd.concat([pd.read_csv(out_dir / f'thresholds_P{s}.csv') for s in subs])
    thr.to_csv(out_dir / 'thresholds.csv', index=False)

    # Paired sign-flip tests.
    tests = []
    for win, g in per_sub.groupby('window'):
        for a, b in PAIRS:
            for col in ('detect_pct', 'lead_med_ms', 'fp_per_min'):
                x = g.pivot(index='pid', columns='detector', values=col)
                if a not in x or b not in x:
                    continue
                d = (x[a] - x[b]).dropna().to_numpy()
                tests.append({'window': win, 'test': f'{a} - {b}', 'quantity': col,
                              'mean': d.mean() if len(d) else np.nan,
                              'n_above': int((d > 0).sum()), 'n': len(d),
                              'p_two_sided': _flip_p(d)})
    tests = pd.DataFrame(tests)
    tests.to_csv(out_dir / 'tests.csv', index=False)

    # Operating curves at fixed false-alarm rates.
    curves = pd.concat([pd.read_csv(out_dir / f'curves_P{s}.csv') for s in subs])
    points = []
    for (pid, fset), g in curves.groupby(['pid', 'features']):
        for fp in FP_POINTS:
            ok = g[g['fp_per_min'] <= fp]
            points.append({'pid': pid, 'features': fset, 'fp_per_min': fp,
                           'detect_pct': ok['detect_pct'].max() if len(ok) else 0.0})
    points = pd.DataFrame(points)
    points.to_csv(out_dir / 'curve_points.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 30,
                           'display.float_format', '{:.3f}'.format):
        print(group.to_string())
        print(tests.to_string())
        print(points.groupby(['features', 'fp_per_min'])['detect_pct'].agg(['mean', 'min', 'max'])
                    .to_string())
        print(thr.groupby('features')[['train_fp_min', 'train_detect']].mean().to_string())
    _plot(per_sub, curves, out_dir, target_fp)


def _clean_fold(data, cleaner):
    # EEG features of every run recomputed with the cleaner of this fold.
    out = {}
    for run, d in data.items():
        X   = d['X'].copy()
        eeg = eeg_features(clean(d['eeg'], cleaner, d['eog']), d['t'])
        X[eeg.columns] = eeg.to_numpy()
        out[run] = {**d, 'X': X}
    return out


def _block_scores(d, cols, c):
    # Out-of-block scores within the single training run.
    t      = d['t']
    edges  = np.linspace(t.min(), t.max() + 1e-9, N_BLOCKS + 1)
    block  = np.clip(np.searchsorted(edges, t, side='right') - 1, 0, N_BLOCKS - 1)
    near   = np.min(np.abs(t[:, None] - edges[None, 1:-1]), axis=1) < BLOCK_GAP / 2
    out    = np.empty(len(t))
    for b in range(N_BLOCKS):
        fit = (block != b) & ~near & (d['label'] >= 0)
        model = make_model(c).fit(d['X'].loc[fit, cols], d['label'][fit])
        out[block == b] = model.predict_proba(d['X'].loc[block == b, cols])[:, 1]
    return out


def _flip_p(d, n=200000, seed=0):
    if len(d) == 0:
        return np.nan
    if len(d) <= 16:
        return sign_flip_p(d)
    rng   = np.random.default_rng(seed)
    signs = rng.choice((-1, 1), size=(n, len(d)))
    return float(np.mean(np.abs((signs * d).mean(axis=1)) >= abs(d.mean()) - 1e-12))


def _plot(per_sub, curves, out_dir, target_fp):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    ax  = axes[0]
    ops = per_sub[per_sub['window'] == MAIN_WINDOW]
    for det, color in (('EEG', 'C2'), ('EOG', 'C4'), ('Cue timer', 'C3'),
                       ('Random (EEG rate)', '0.5')):
        g = ops[ops['detector'] == det]
        ax.scatter(g['lead_med_ms'], g['detect_pct'], color=color, s=18,
                   label=f'{det} ({g["detect_pct"].mean():.1f}%)')
    ax.set_xlabel('Median lead before onset (ms)')
    ax.set_ylabel('Detection rate (%)')
    ax.set_title(f'Window [onset-1.0, onset+0.15] s, threshold for {target_fp:g} FP/min',
                 fontsize=9)
    ax.legend(fontsize=7)
    ax = axes[1]
    for fset, color in (('EEG', 'C2'), ('EOG', 'C4')):
        for _, g in curves[curves['features'] == fset].groupby('pid'):
            g = g.sort_values('fp_per_min')
            ax.plot(g['fp_per_min'], g['detect_pct'], color=color, lw=0.6, alpha=0.5)
    ax.set_xscale('log')
    ax.set_xlim(0.1, 30)
    ax.set_xlabel('False alarms per min')
    ax.set_ylabel('Detection rate (%)')
    ax.set_title('Operating curves per subject (green EEG, purple EOG)', fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / 'pseudo_online.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main()

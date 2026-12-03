import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from reach_or_cue.config import BLOCK_GAP, MAIN_WINDOW, N_BLOCKS, TARGET_FP, WINDOWS
from reach_or_cue.evaluation import C_GRID, make_model
from reach_or_cue.features import eeg_features
from reach_or_cue.ica import clean, load_cleaner
from reach_or_cue.kueper import label_times, load_set, movements, prep_windows, since_push
from reach_or_cue.online import (N_RANDOM, choose_threshold, detect_events, random_events,
                                 score_all, sign_flip_p, timer_delay)

# Window-level detectors.
EEG      = 'EEG'
SINCE    = 'Time since last movement'
FEATURES = (EEG, SINCE)

# Timer after the last switch push.
TIMER_GRID = np.round(np.arange(0.0, 20.0001, 0.01), 4) # s

# Random seed.
SEED = 0

# First batch, with motion-capture onsets.
MOCAP_SUBJECTS = ('AV82', 'JD68', 'JV43', 'QS70', 'RA12', 'UP28', 'XP01', 'ZS27')


def main():
    parser = argparse.ArgumentParser(description='Kueper dev sets: window-level EEG and '
                                                 'time-since-last-movement AUC, and a '
                                                 'pseudo-online EEG detector with timer and '
                                                 'random references.')
    parser.add_argument('data_root', help='EEG_dataset folder')
    parser.add_argument('split', help='split.csv')
    parser.add_argument('--onset', choices=('s22', 's100'), default='s22')
    parser.add_argument('--participants')
    parser.add_argument('--out', default='kueper_detect_out')
    parser.add_argument('--stage', choices=('fit', 'summarize'), default='fit')
    parser.add_argument('--target-fp', type=float, default=TARGET_FP)
    parser.add_argument('--ica', help='folder holding fold-wise cleaner_<pid>_<set>.npz')
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    split = pd.read_csv(args.split)
    pids  = (args.participants.split(',') if args.participants else
             list(MOCAP_SUBJECTS) if args.onset == 's100' else
             sorted(split['participant'].unique()))
    if args.stage == 'fit':
        for pid in pids:
            fit_participant(Path(args.data_root), split, pid, args.onset, out_dir, args.target_fp,
                            args.ica)
    else:
        summarize(pids, out_dir)


def fit_participant(root, split, pid, onset, out_dir, target_fp, ica=None):
    if (out_dir / f'events_{pid}.csv').exists():
        print(f'{pid}: cached')
        return
    rng  = np.random.default_rng(SEED + sum(map(ord, pid)))
    dev  = split[(split['participant'] == pid) & (split['split'] == 'dev')]
    data = {}
    for r in dev.itertuples():
        d  = load_set(root, r.file)
        mv = movements(d['markers'], onset)
        t, label = label_times(d['duration'], mv, d['markers'])
        X = eeg_features(d['eeg'], t)
        X[SINCE] = since_push(t, d['markers'])
        data[r.set] = {'t': t, 'label': label, 'X': X, 'mv': mv, 'mk': d['markers'],
                       'prep': prep_windows(mv, d['markers'], t, *WINDOWS[MAIN_WINDOW])}
        if ica is not None:
            data[r.set]['eeg'] = d['eeg']
    sets = sorted(data)
    cols = {EEG: [c for c in data[sets[0]]['X'].columns if c.startswith('eeg_')], SINCE: [SINCE]}

    fold_rows, thr_rows, ev_rows, delays = [], [], [], []
    for held in sets:
        train = [s for s in sets if s != held][0]
        tr, va = data[train], data[held]
        if ica is not None:
            cleaner = load_cleaner(ica, pid, held)
            tr, va  = (_clean(d, cleaner) for d in (tr, va))
        w_tr = _windows(tr)
        w_va = va['X'][va['label'] >= 0].assign(label=va['label'][va['label'] >= 0])

        # Window-level AUC with C chosen on inner blocks.
        model = {}
        for name in FEATURES:
            c, inner_auc = _select_c(w_tr, cols[name])
            model[name] = make_model(c).fit(w_tr[cols[name]], w_tr['label'])
            auc = roc_auc_score(w_va['label'], model[name].predict_proba(w_va[cols[name]])[:, 1])
            fold_rows.append({'participant': pid, 'onset': onset, 'held_set': held,
                              'features': name, 'auc': auc, 'c_chosen': c,
                              'inner_auc': inner_auc, 'n_pos': int(w_va['label'].sum()),
                              'n_rest': int((w_va['label'] == 0).sum())})

        # Pseudo-online EEG detector, threshold on out-of-block training scores.
        c     = float(model[EEG][-1].C)
        oof   = {train: _block_scores(tr, cols[EEG], c)}
        th, fp, det = choose_threshold(oof, {train: tr}, [train], target_fp)
        thr_rows.append({'participant': pid, 'held_set': held, 'threshold': th,
                         'train_fp_min': fp, 'train_detect': det})
        score = model[EEG].predict_proba(va['X'][cols[EEG]])[:, 1]
        trig  = detect_events(va['t'], score, th)
        preps = {name: prep_windows(va['mv'], va['mk'], va['t'], *w)
                 for name, w in WINDOWS.items()}
        ev_rows += score_all(pid, held, EEG, trig, preps)
        rate = len(trig) / ((va['t'][-1] - va['t'][0]) / 60)
        for rep in range(N_RANDOM):
            ev_rows += score_all(pid, held, 'Random (EEG rate)',
                                 random_events(rng, rate, va['t'][0], va['t'][-1]), preps, rep)

        # Timer after the last switch push, delay chosen on the other dev set.
        mv_tr = tr['mv'].assign(hand_start=tr['mv']['onset'].where(tr['mv']['valid']),
                                rt=tr['mv']['since_push'])
        push  = va['mk'].loc[va['mk']['code'] == 23, 'time'].to_numpy()
        for name, (pre, post) in WINDOWS.items():
            dl   = timer_delay(mv_tr, pre, post, grid=TIMER_GRID)
            ev_rows += [r for r in score_all(pid, held, 'Timer after last movement',
                                             np.sort(push + dl), preps) if r['window'] == name]
            delays.append({'participant': pid, 'held_set': held, 'window': name, 'd': dl})
        print(f'{pid} set {held}: done', flush=True)
    pd.DataFrame(fold_rows).to_csv(out_dir / f'folds_{pid}.csv', index=False)
    pd.DataFrame(thr_rows).to_csv(out_dir / f'thresholds_{pid}.csv', index=False)
    pd.DataFrame(delays).to_csv(out_dir / f'timer_delays_{pid}.csv', index=False)
    pd.DataFrame(ev_rows).to_csv(out_dir / f'events_{pid}.csv', index=False)
    print(f'{pid}: dev sets {sets}, test set untouched', flush=True)


def summarize(pids, out_dir):
    folds = pd.concat([pd.read_csv(out_dir / f'folds_{p}.csv') for p in pids], ignore_index=True)
    folds.to_csv(out_dir / 'folds.csv', index=False)
    subj = folds.groupby(['participant', 'features'])[['auc', 'inner_auc']].mean().unstack()
    subj.to_csv(out_dir / 'subject_auc.csv')
    ev = pd.concat([pd.read_csv(out_dir / f'events_{p}.csv') for p in pids], ignore_index=True)
    ev['leads'] = ev['leads'].fillna('')
    agg = (ev.groupby(['pid', 'detector', 'window', 'rep'])
             .agg(n_trials=('n_trials', 'sum'), n_hit=('n_hit', 'sum'), n_fp=('n_fp', 'sum'),
                  free_min=('free_min', 'sum'),
                  leads=('leads', lambda s: ';'.join(x for x in s if x)))
             .reset_index())
    agg['lead_med_ms'] = agg['leads'].map(
        lambda s: 1000 * np.median(np.array(s.split(';'), float)) if s else np.nan)
    agg['detect_pct'] = 100 * agg['n_hit'] / agg['n_trials']
    agg['fp_per_min'] = agg['n_fp'] / agg['free_min']
    per = agg.groupby(['pid', 'detector', 'window'])[['detect_pct', 'lead_med_ms',
                                                      'fp_per_min']].mean().reset_index()
    per.to_csv(out_dir / 'operating_points.csv', index=False)
    delays = pd.concat([pd.read_csv(out_dir / f'timer_delays_{p}.csv') for p in pids])
    delays.to_csv(out_dir / 'timer_delays.csv', index=False)

    tests = []
    a = subj['auc']
    for x, y in ((EEG, SINCE), (EEG, None), (SINCE, None)):
        d = (a[x] - (a[y] if y else 0.5)).to_numpy()
        tests.append({'test': f'{x} - {y or 0.5}', 'mean': d.mean(),
                      'n_above': int((d > 0).sum()), 'n': len(d), 'p_two_sided': sign_flip_p(d)})
    gap = (subj['inner_auc'] - subj['auc']).stack().rename('inner_minus_outer')
    for (x, y) in (('Timer after last movement', EEG), (EEG, 'Random (EEG rate)')):
        for win, g in per.groupby('window'):
            for col in ('detect_pct', 'lead_med_ms'):
                p = g.pivot(index='pid', columns='detector', values=col)
                d = (p[x] - p[y]).dropna().to_numpy()
                tests.append({'test': f'{win}: {x} - {y}, {col}', 'mean': d.mean() if len(d)
                              else np.nan, 'n_above': int((d > 0).sum()), 'n': len(d),
                              'p_two_sided': sign_flip_p(d) if len(d) else np.nan})
    tests = pd.DataFrame(tests)
    tests.to_csv(out_dir / 'tests.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 30,
                           'display.float_format', '{:.3f}'.format):
        print(subj.to_string())
        print(subj.mean().to_string())
        print(gap.groupby(level='features').describe().to_string())
        print(per.groupby(['window', 'detector'])[['detect_pct', 'lead_med_ms', 'fp_per_min']]
                 .mean().to_string())
        print(delays.groupby('window')['d'].describe().to_string())
        print(tests.to_string(index=False))
        print('C at grid ends:', folds.groupby('features')['c_chosen']
              .apply(lambda s: int(s.isin([C_GRID[0], C_GRID[-1]]).sum())).to_dict())


def _clean(d, cleaner):
    # EEG features recomputed with the cleaner of this fold.
    X   = d['X'].copy()
    eeg = eeg_features(clean(d['eeg'], cleaner), d['t'])
    X[eeg.columns] = eeg.to_numpy()
    return {**d, 'X': X}


def _windows(d):
    w = d['X'][d['label'] >= 0].assign(label=d['label'][d['label'] >= 0],
                                       t=d['t'][d['label'] >= 0])
    edges = np.linspace(d['t'].min(), d['t'].max() + 1e-9, N_BLOCKS + 1)
    t     = w['t'].to_numpy()
    w['block'] = np.clip(np.searchsorted(edges, t, side='right') - 1, 0, N_BLOCKS - 1)
    near  = np.min(np.abs(t[:, None] - edges[None, 1:-1]), axis=1) < BLOCK_GAP / 2
    return w[~near]


def _select_c(w, cols):
    scores = []
    for c in C_GRID:
        aucs = []
        for b in range(N_BLOCKS):
            fit, val = w[w['block'] != b], w[w['block'] == b]
            if val['label'].nunique() < 2:
                continue
            m = make_model(c).fit(fit[cols], fit['label'])
            aucs.append(roc_auc_score(val['label'], m.predict_proba(val[cols])[:, 1]))
        scores.append(np.mean(aucs))
    k = int(np.argmax(scores))
    return C_GRID[k], float(scores[k])


def _block_scores(d, cols, c):
    t     = d['t']
    edges = np.linspace(t.min(), t.max() + 1e-9, N_BLOCKS + 1)
    block = np.clip(np.searchsorted(edges, t, side='right') - 1, 0, N_BLOCKS - 1)
    near  = np.min(np.abs(t[:, None] - edges[None, 1:-1]), axis=1) < BLOCK_GAP / 2
    out   = np.empty(len(t))
    for b in range(N_BLOCKS):
        fit = (block != b) & ~near & (d['label'] >= 0)
        m   = make_model(c).fit(d['X'].loc[fit, cols], d['label'][fit])
        out[block == b] = m.predict_proba(d['X'].loc[block == b, cols])[:, 1]
    return out


if __name__ == '__main__':
    main()

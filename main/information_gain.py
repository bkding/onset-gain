import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

from reach_or_cue.cli import causal, participants, score_clip
from reach_or_cue.config import BLOCK_GAP, N_BLOCKS
from reach_or_cue.evaluation import C_GRID, make_model
from reach_or_cue.features import F_MRCP, eeg_features
from reach_or_cue.gain import STRICT, gain_subject, main_mode
from reach_or_cue.ica import clean, load_cleaner
from reach_or_cue.inject import inject_onsets
from reach_or_cue.slots import (C_STAGE2, LABELS, LOADERS, POST_KEYS, PRE_KEYS, block_ids, boot_ci,
                                flip_p, holm, slot_labels)
from reach_or_cue.timing import N_KNOTS, STATES, TIME_SPEC, make_timing_model

# Signals per dataset; Time is the baseline.
SIGNALS = {'way':    ('Time', 'EEG', 'EEG-noICA', 'EMG', 'EEG+EMG'),
           'thapa':  ('Time', 'EEG', 'EEG-noICA', 'EOG'),
           'kueper': ('Time', 'EEG', 'EEG-noICA')}

# Threads for the inner C search.
N_THREADS = int(os.environ.get('SLOT_THREADS', '3'))


def main():
    parser = argparse.ArgumentParser(description='Lead-slot information gain of EEG (and EMG, '
                                                 'EOG) over a discrete-time timing model.')
    parser.add_argument('dataset', choices=('way', 'thapa', 'kueper'))
    parser.add_argument('data_root')
    parser.add_argument('--events', help='Thapa events folder or Kueper split.csv')
    parser.add_argument('--participants')
    parser.add_argument('--out', default='slot_out')
    parser.add_argument('--stage', choices=('fit', 'gain', 'summarize'), default='fit')
    parser.add_argument('--labels', default=None,
                        help='way: audit or audit_bk; thapa: dataset or audit')
    parser.add_argument('--ica', help='folder holding cleaner_<pid>_<run>.npz')
    parser.add_argument('--signals', help='comma-separated subset of signals')
    parser.add_argument('--keys', help='comma-separated label keys, e.g. -0.50,+0.00,det')
    parser.add_argument('--timing-from', help='fit folder whose Time scores are reused')
    parser.add_argument('--scores', help='extra fit folders for the gain stage, comma-separated')
    parser.add_argument('--mrcp-low', type=float, default=F_MRCP[0], help='MRCP high-pass, Hz')
    parser.add_argument('--inject', type=float, default=0.0, help='injected amplitude, uV')
    parser.add_argument('--time-clip', action='store_true',
                        help='clip time variables to the training range (diagnostic)')
    parser.add_argument('--stage2-c', type=float, default=C_STAGE2, help='second-stage C')
    parser.add_argument('--main-mode', choices=('loose', 'strict'),
                        help='second-stage main mode (default per dataset)')
    parser.add_argument('--causal-sample', action='store_true',
                        help='features at the last sample at or before each grid point')
    parser.add_argument('--score-clip', action='store_true',
                        help='clip first-stage scores to the second-stage training range')
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pids = participants(args)
    if args.stage == 'fit':
        for pid in pids:
            fit_subject(args, pid, out_dir)
            gain_subject(args, pid, out_dir)
    elif args.stage == 'gain':
        for pid in pids:
            gain_subject(args, pid, out_dir, force=True)
    else:
        summarize(args, pids, out_dir)


def fit_subject(args, pid, out_dir):
    if (out_dir / f'oos_{pid}.npz').exists():
        print(f'{pid}: cached')
        return
    ds      = args.dataset
    signals = tuple(args.signals.split(',')) if args.signals else SIGNALS[ds]
    keys    = tuple(args.keys.split(',')) if args.keys else tuple(LABELS)
    units   = LOADERS[ds](args, pid)
    runs    = sorted(units)
    print(f'{pid}: loaded runs {runs}', flush=True)

    # Labels per key and run.
    arrays, label_rows = {}, []
    for k in keys:
        u, width = LABELS[k]
        for r in runs:
            y, hits = slot_labels(units[r]['t'], units[r]['moves'], units[r]['rs'], u, width)
            units[r].setdefault('y', {})[k] = y
            arrays[f'lab|{k}|{r}'] = y
            label_rows.append({'pid': pid, 'key': k, 'run': r, 'n_trials': len(hits),
                               'n_pos': int((y == 1).sum()), 'n_neg': int((y == 0).sum())})
    for r in runs:
        arrays[f't|{r}'] = units[r]['t']

    # Synthetic potentials added before cleaning.
    if args.inject:
        for r in runs:
            units[r]['eeg'] = inject_onsets(units[r]['eeg'], units[r]['t_onsets'], args.inject)

    # Fold-independent features.
    band  = (args.mrcp_low, F_MRCP[1])
    fixed = {}
    if 'EEG-noICA' in signals:
        fixed['EEG-noICA'] = {r: eeg_features(units[r]['eeg'], units[r]['t'], band=band,
                                              causal=causal(args)).to_numpy() for r in runs}
    if 'EMG' in signals or 'EEG+EMG' in signals:
        fixed['EMG'] = {r: units[r]['emg'].to_numpy() for r in runs}
    if 'EOG' in signals:
        fixed['EOG'] = {r: units[r]['eog'].to_numpy() for r in runs}

    timing_src = np.load(Path(args.timing_from) / f'oos_{pid}.npz') if args.timing_from else None
    strict_keys, strict_models = STRICT[ds]
    c_rows = []
    for held in runs:
        train = [r for r in runs if r != held]
        feats = dict(fixed)
        if 'EEG' in signals or 'EEG+EMG' in signals:
            cleaner = load_cleaner(args.ica, pid, held)
            eeg = {r: eeg_features(units[r]['eeg'] if cleaner is None else
                                   clean(units[r]['eeg'], cleaner), units[r]['t'],
                                   band=band, causal=causal(args)).to_numpy() for r in runs}
            feats['EEG'] = eeg
            if 'EEG+EMG' in signals:
                feats['EEG+EMG'] = {r: np.hstack([eeg[r], fixed['EMG'][r]]) for r in runs}
        if len(train) == 1:
            arrays[f'gap|{held}|{train[0]}'] = block_ids(units[train[0]]['t'])[1]

        for k in keys:
            y = {r: units[r]['y'][k] for r in runs}
            if not any((y[r] == 1).any() for r in train) or not (y[held] >= 0).any():
                continue
            for name in signals:
                if name == 'Time' and timing_src is not None:
                    for key in timing_src.files:
                        if key.startswith(f'Time|{k}|') or key.startswith(f'blk|Time|{k}|{held}|'):
                            arrays[key] = timing_src[key]
                    continue
                if name == 'Time':
                    X     = {r: units[r]['time'] for r in runs}
                    build = _timing_builder(ds, args.time_clip)
                    crit  = 'logloss'
                else:
                    X     = feats[name]
                    build = make_model
                    crit  = 'auc'
                c, inner = _select_c(X, y, train, units, build, crit)
                m = build(c).fit(*_stack(X, y, train, units))
                arrays[f'{name}|{k}|{held}'] = _decision(m, X[held]).astype(np.float32)
                c_rows.append({'pid': pid, 'held': held, 'key': k, 'model': name, 'c': c,
                               'inner': inner})
                if k in strict_keys and (strict_models is None or name in strict_models):
                    for r, s in _strict_scores(X, y, train, units, build, c).items():
                        arrays[f'blk|{name}|{k}|{held}|{r}'] = s.astype(np.float32)
        print(f'  {pid} {held}: done', flush=True)

    np.savez_compressed(out_dir / f'oos_{pid}.npz', **arrays)
    pd.DataFrame(label_rows).to_csv(out_dir / f'labels_{pid}.csv', index=False)
    pd.DataFrame(c_rows).to_csv(out_dir / f'c_{pid}.csv', index=False)
    print(f'{pid}: done, test runs untouched', flush=True)


def summarize(args, pids, out_dir):
    gain = pd.concat([pd.read_csv(out_dir / f'gain_{p}.csv', dtype={'key': str}) for p in pids],
                     ignore_index=True)
    gain.to_csv(out_dir / 'gain_folds.csv', index=False)
    if score_clip(args):
        pd.concat([pd.read_csv(out_dir / f'clip_{p}.csv', dtype={'key': str}) for p in pids],
                  ignore_index=True).to_csv(out_dir / 'clip_folds.csv', index=False)
    lab_files = [out_dir / f'labels_{p}.csv' for p in pids]
    labs = None
    if all(f.exists() for f in lab_files):
        labs = pd.concat([pd.read_csv(f, dtype={'key': str}) for f in lab_files], ignore_index=True)
        labs.groupby(['pid', 'key'])['n_trials'].sum().unstack('key').to_csv(
            out_dir / 'n_trials.csv')

    subj = (gain.groupby(['pid', 'key', 'comparison', 'mode'])
                .agg(ll0=('ll0', 'sum'), ll1=('ll1', 'sum'), n_trials=('n_trials', 'sum'),
                     auc0=('auc0', 'mean'), auc1=('auc1', 'mean'), coef=('coef_added', 'mean'),
                     auc_signal=('auc_signal', 'mean'))
                .reset_index())
    subj['dI'] = (subj['ll1'] - subj['ll0']) / (subj['n_trials'] * np.log(2))
    subj['dAUC'] = subj['auc1'] - subj['auc0']
    subj.to_csv(out_dir / 'subject_gain.csv', index=False)

    rows = []
    for (comp, mode), g in subj.groupby(['comparison', 'mode']):
        for k, gk in g.groupby('key'):
            d = gk['dI'].to_numpy()
            lo, hi = boot_ci(d)
            rows.append({'comparison': comp, 'mode': mode, 'key': k, 'n': len(d),
                         'dI_mean': d.mean(), 'ci_low': lo, 'ci_high': hi,
                         'n_pos': int((d > 0).sum()), 'p': flip_p(d),
                         'dAUC_mean': gk['dAUC'].mean(), 'dAUC_n_pos': int((gk['dAUC'] > 0).sum()),
                         'dAUC_p': flip_p(gk['dAUC'].to_numpy()),
                         'auc_signal': gk['auc_signal'].mean()})
    group = pd.DataFrame(rows)
    group['main'] = group['mode'] == main_mode(args)
    group['p_holm'] = np.nan
    for (comp, mode), g in group.groupby(['comparison', 'mode']):
        pre = g[g['key'].isin(PRE_KEYS)]
        group.loc[pre.index, 'p_holm'] = holm(pre['p'].to_numpy())
    order = {k: i for i, k in enumerate(PRE_KEYS + POST_KEYS + ('det',))}
    group = group.assign(o=group['key'].map(order)).sort_values(['comparison', 'mode', 'o'])
    group.drop(columns='o').to_csv(out_dir / 'group_gain.csv', index=False)

    # Calibration of the time model (second stage, main mode): deciles of predicted probability.
    cal_files = [out_dir / f'calib_{p}.csv.gz' for p in pids]
    if all(f.exists() for f in cal_files):
        cal = pd.concat([pd.read_csv(f, dtype={'key': str}) for f in cal_files], ignore_index=True)
        cal['bin'] = cal.groupby('key')['p'].transform(
            lambda p: pd.qcut(p.rank(method='first'), 10, labels=False))
        cal = (cal.groupby(['key', 'bin']).agg(p_mean=('p', 'mean'), observed=('y', 'mean'),
                                               n=('y', 'size')).reset_index())
        cal.to_csv(out_dir / 'calibration_time_model.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 30,
                           'display.float_format', '{:.4f}'.format):
        print(group.drop(columns='o').to_string(index=False))
        if labs is not None:
            print(labs.groupby('key')['n_trials'].describe().to_string())


def _timing_builder(ds, clip=False):
    return lambda c: make_timing_model(c, TIME_SPEC[ds], list(STATES[ds]), N_KNOTS,
                                       class_weight=None, clip=clip)


def _rows(X, idx):
    return X.iloc[idx] if isinstance(X, pd.DataFrame) else X[idx]


def _concat(parts):
    return pd.concat(parts, ignore_index=True) if isinstance(parts[0], pd.DataFrame) \
        else np.vstack(parts)


def _stack(X, y, runs, units, mask=None):
    xs, ys = [], []
    for r in runs:
        keep = y[r] >= 0
        if mask is not None:
            keep = keep & mask[r]
        idx = np.flatnonzero(keep)
        xs.append(_rows(X[r], idx))
        ys.append(y[r][idx])
    return _concat(xs), np.concatenate(ys).astype(int)


def _inner_groups(X, y, train, units):
    # Inner groups: training runs, or time blocks of the single run cut on labeled points.
    if len(train) >= 2:
        Xs, ys = _stack(X, y, train, units)
        g = np.concatenate([np.full(int((y[r] >= 0).sum()), r) for r in train])
        return Xs, ys, g
    r    = train[0]
    keep = y[r] >= 0
    t    = units[r]['t'][keep]
    edges = np.linspace(t.min(), t.max() + 1e-9, N_BLOCKS + 1)
    block = np.clip(np.searchsorted(edges, t, side='right') - 1, 0, N_BLOCKS - 1)
    near  = np.min(np.abs(t[:, None] - edges[None, 1:-1]), axis=1) < BLOCK_GAP / 2
    idx   = np.flatnonzero(keep)[~near]
    return _rows(X[r], idx), y[r][idx].astype(int), block[~near]


def _select_c(X, y, train, units, build, crit):
    Xs, ys, g = _inner_groups(X, y, train, units)
    groups = sorted(np.unique(g))

    def one(c, grp):
        fit, val = g != grp, g == grp
        if ys[fit].sum() == 0 or ys[fit].sum() == fit.sum():
            return c, grp, np.nan, 0
        if crit == 'auc' and (ys[val].sum() == 0 or ys[val].sum() == val.sum()):
            return c, grp, np.nan, 0
        m = build(c).fit(_rows(Xs, np.flatnonzero(fit)), ys[fit])
        if crit == 'auc':
            return c, grp, roc_auc_score(ys[val], _decision(m, _rows(Xs, np.flatnonzero(val)))), 1
        p = np.clip(m.predict_proba(_rows(Xs, np.flatnonzero(val)))[:, 1], 1e-12, 1 - 1e-12)
        yv = ys[val]
        return c, grp, -np.sum(yv * np.log(p) + (1 - yv) * np.log(1 - p)), int(val.sum())

    res = Parallel(n_jobs=N_THREADS, prefer='threads')(delayed(one)(c, grp)
                                                        for c in C_GRID for grp in groups)
    score = []
    for c in C_GRID:
        vals = [(v, n) for cc, _, v, n in res if cc == c and np.isfinite(v)]
        if not vals:
            score.append(np.nan)
        elif crit == 'auc':
            score.append(np.mean([v for v, _ in vals]))
        else:
            score.append(-sum(v for v, _ in vals) / sum(n for _, n in vals))
    if np.all(np.isnan(score)):
        return 1.0, np.nan
    k = int(np.nanargmax(score))
    return C_GRID[k], float(score[k] if crit == 'auc' else -score[k])


def _decision(m, X):
    return m.decision_function(X)


def _strict_scores(X, y, train, units, build, c):
    # Values on the training runs from models that never saw them, C kept from the outer fold.
    out = {}
    if len(train) >= 2:
        for j in train:
            rest = [r for r in train if r != j]
            if not any((y[r] == 1).any() for r in rest):
                continue
            m = build(c).fit(*_stack(X, y, rest, units))
            out[j] = _decision(m, X[j])
        return out
    j = train[0]
    block, gap = block_ids(units[j]['t'])
    s = np.full(len(block), np.nan)
    for b in range(N_BLOCKS):
        mask = {j: (block != b) & ~gap}
        Xs, ys = _stack(X, y, [j], units, mask)
        if ys.sum() == 0:
            continue
        m = build(c).fit(Xs, ys)
        s[block == b] = _decision(m, _rows(X[j], np.flatnonzero(block == b)))
    out[j] = s
    return out


if __name__ == '__main__':
    main()

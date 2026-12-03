import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from reach_or_cue.config import BLOCK_GAP, N_BLOCKS
from reach_or_cue.evaluation import C_GRID, make_model
from reach_or_cue.features import eeg_features
from reach_or_cue.online import sign_flip_p
from reach_or_cue.ica import clean, load_cleaner
from reach_or_cue.thapa import audit_labels, cue_state, eog_features, label_times, load_run

# Rest definitions and detectors.
RESTS    = ('pre', 'post', 'all')
FEATURES = {'EEG': 'eeg_', 'EOG': 'eog_'}
CUE      = 'Cue (tone on)'

# Paired comparisons: a - b.
PAIRS = (('EEG', 'EOG'), (CUE, 'EEG'), (CUE, 'EOG'))


def main():
    parser = argparse.ArgumentParser(description='Thapa dev runs: window-level EEG, EOG-only and '
                                                 'cue-only AUC under three rest definitions.')
    parser.add_argument('data_root', help='extracted BIDS folder')
    parser.add_argument('events_dir', help='folder holding events_sub##.csv from onsets_thapa.py')
    parser.add_argument('--subjects', default=','.join(str(s) for s in range(1, 24)))
    parser.add_argument('--out', default='thapa_baseline_out')
    parser.add_argument('--stage', choices=('fit', 'summarize'), default='fit')
    parser.add_argument('--exclude-manual', action='store_true',
                        help='drop manually corrected onsets from positives and trial rests')
    parser.add_argument('--coupling', help='per_subject.csv with the tone-to-onset median')
    parser.add_argument('--labels', choices=('dataset', 'audit'), default='dataset')
    parser.add_argument('--ica', help='folder holding fold-wise cleaner_<sub>_<run>.npz')
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    subs = [int(s) for s in args.subjects.split(',')]
    if args.stage == 'fit':
        for sub in subs:
            fit_subject(Path(args.data_root), Path(args.events_dir), sub, out_dir,
                        args.exclude_manual, args.labels, args.ica)
    else:
        summarize(subs, out_dir, args.coupling)


def fit_subject(root, events_dir, sub, out_dir, exclude_manual, labels='dataset', ica=None):
    if (out_dir / f'folds_sub{sub:02d}.csv').exists():
        print(f'sub-{sub:02d}: cached')
        return
    ev_all = pd.read_csv(events_dir / f'events_sub{sub:02d}.csv')
    if labels == 'audit':
        ev_all = audit_labels(ev_all)
    windows = {rest: [] for rest in RESTS}
    raw     = {}
    for (ses, run), ev in ev_all.groupby(['ses', 'run']):
        ev   = ev.sort_values('tone').reset_index(drop=True)
        data = load_run(root, sub, ses, run)
        if ica is not None:
            raw[run] = (data['eeg'], data['eog'])
        keep = ~ev['manual'] if exclude_manual else None
        for rest in RESTS:
            t, label = label_times(data['duration'], ev, rest, keep)
            t, label = t[label >= 0], label[label >= 0]
            w = pd.concat([eeg_features(data['eeg'], t), eog_features(data['eog'], t)], axis=1)
            w['cue']   = cue_state(t, ev).astype(float)
            w['label'] = label
            w['run']   = run
            w['t']     = t
            windows[rest].append(w)
        print(f'sub-{sub:02d} run-{run:04d}: {int((ev["valid"]).sum())} valid trials', flush=True)

    rows, counts = [], []
    for rest in RESTS:
        w = pd.concat(windows[rest], ignore_index=True)
        counts.append({'sub': sub, 'rest': rest, 'n_pos': int(w['label'].sum()),
                       'n_rest': int((w['label'] == 0).sum()),
                       'rest_min': (w['label'] == 0).sum() * 0.05 / 60})
        if ica is None:
            rows += _cross_validate(sub, rest, w)
            continue

        # Fold-wise cleaned EEG features; EOG features unchanged.
        for held in sorted(w['run'].unique()):
            cleaner = load_cleaner(ica, sub, held)
            parts   = []
            for run, g in w.groupby('run', sort=True):
                eeg = eeg_features(clean(raw[run][0], cleaner, raw[run][1]), g['t'].to_numpy())
                parts.append(pd.concat([eeg, g.drop(columns=eeg.columns)
                                         .reset_index(drop=True)], axis=1))
            rows += _cross_validate(sub, rest, pd.concat(parts, ignore_index=True), held)
    pd.DataFrame(rows).to_csv(out_dir / f'folds_sub{sub:02d}.csv', index=False)
    pd.DataFrame(counts).to_csv(out_dir / f'counts_sub{sub:02d}.csv', index=False)
    print(f'sub-{sub:02d}: done', flush=True)


def summarize(subs, out_dir, coupling):
    folds  = pd.concat([pd.read_csv(out_dir / f'folds_sub{s:02d}.csv') for s in subs],
                       ignore_index=True)
    counts = pd.concat([pd.read_csv(out_dir / f'counts_sub{s:02d}.csv') for s in subs],
                       ignore_index=True)
    folds.to_csv(out_dir / 'folds.csv', index=False)
    counts.to_csv(out_dir / 'counts.csv', index=False)
    subject = (folds.groupby(['sub', 'rest', 'features'])['auc'].mean()
                    .unstack(['rest', 'features']))
    subject.to_csv(out_dir / 'subject_auc.csv')

    # Paired sign-flip tests per rest definition.
    tests = []
    for rest in RESTS:
        s = subject[rest]
        for a, b in PAIRS:
            if a not in s or b not in s:
                continue
            d = (s[a] - s[b]).dropna().to_numpy()
            tests.append({'rest': rest, 'comparison': f'{a} - {b}', 'n': len(d),
                          'mean_diff': d.mean(), 'n_positive': int((d > 0).sum()),
                          'p_two_sided': sign_flip_p(d) if len(d) <= 20 else _flip_mc(d)})
        for f in [f for f in ('EEG', 'EOG') if f in s]:
            d = (s[f] - 0.5).dropna().to_numpy()
            tests.append({'rest': rest, 'comparison': f'{f} - 0.5', 'n': len(d),
                          'mean_diff': d.mean(), 'n_positive': int((d > 0).sum()),
                          'p_two_sided': sign_flip_p(d) if len(d) <= 20 else _flip_mc(d)})
    tests = pd.DataFrame(tests)
    tests.to_csv(out_dir / 'paired_tests.csv', index=False)
    inner = folds.groupby(['rest', 'features'])[['auc', 'inner_auc']].mean()
    grid_edge = (folds[folds['features'] != CUE]
                 .assign(edge=lambda d: d['c_chosen'].isin([C_GRID[0], C_GRID[-1]]))
                 .groupby(['rest', 'features'])['edge'].agg(['sum', 'size']))
    with pd.option_context('display.width', 250, 'display.max_columns', 30,
                           'display.float_format', '{:.3f}'.format):
        print(counts.pivot(index='sub', columns='rest', values=['n_pos', 'n_rest']).to_string())
        print(subject.to_string())
        print(subject.mean().to_string())
        print(tests.to_string(index=False))
        print(inner.to_string())
        print(grid_edge.to_string())
    _plot(subject, out_dir, coupling)


def _cross_validate(sub, rest, w, held_only=None, features=FEATURES):
    rows = []
    runs = sorted(w['run'].unique())
    for held in runs:
        train, val = w[w['run'] != held], w[w['run'] == held]
        if val['label'].nunique() < 2 or train['label'].nunique() < 2:
            continue
        if held_only is not None and held != held_only:
            continue
        inner = train if train['run'].nunique() >= 2 else _blocks(train)
        base  = {'sub': sub, 'rest': rest, 'held_run': held, 'n_pos': int(val['label'].sum()),
                 'n_rest': int((val['label'] == 0).sum()),
                 'inner': 'runs' if inner is train else 'blocks'}
        for name, prefix in features.items():
            cols = [c for c in w.columns if c.startswith(prefix)]
            c, inner_auc = _select_c(inner, cols)
            model = make_model(c).fit(train[cols], train['label'])
            auc   = roc_auc_score(val['label'], model.predict_proba(val[cols])[:, 1])
            rows.append({**base, 'features': name, 'auc': auc, 'c_chosen': c,
                         'inner_auc': inner_auc, 'n_iter': int(model[-1].n_iter_[0])})
        rows.append({**base, 'features': CUE, 'auc': roc_auc_score(val['label'], val['cue']),
                     'c_chosen': np.nan, 'inner_auc': np.nan, 'n_iter': 0})
    return rows


def _select_c(train, cols):
    scores = []
    for c in C_GRID:
        aucs = []
        for held in sorted(train['run'].unique()):
            fit, val = train[train['run'] != held], train[train['run'] == held]
            if val['label'].nunique() < 2 or fit['label'].nunique() < 2:
                continue
            model = make_model(c).fit(fit[cols], fit['label'])
            aucs.append(roc_auc_score(val['label'], model.predict_proba(val[cols])[:, 1]))
        scores.append(np.mean(aucs) if aucs else np.nan)
    k = int(np.nanargmax(scores))
    return C_GRID[k], float(scores[k])


def _blocks(train):
    # Contiguous time blocks of the single training run, with gaps dropped.
    t     = train['t'].to_numpy()
    edges = np.linspace(t.min(), t.max() + 1e-9, N_BLOCKS + 1)
    block = np.clip(np.searchsorted(edges, t, side='right') - 1, 0, N_BLOCKS - 1)
    near  = np.min(np.abs(t[:, None] - edges[None, 1:-1]), axis=1) < BLOCK_GAP / 2
    return train.assign(run=block)[~near]


def _flip_mc(d, n=200000, seed=0):
    rng   = np.random.default_rng(seed)
    signs = rng.choice((-1, 1), size=(n, len(d)))
    return float(np.mean(np.abs((signs * d).mean(axis=1)) >= abs(d.mean()) - 1e-12))


def _plot(subject, out_dir, coupling):
    order = subject.index
    lat   = None
    if coupling:
        lat   = pd.read_csv(coupling, index_col='sub')['median']
        order = lat.reindex(subject.index).sort_values().index
    fig, axes = plt.subplots(1, len(RESTS), figsize=(16, 4), sharey=True)
    for ax, rest in zip(axes, RESTS):
        s = subject[rest].loc[order]
        x = np.arange(len(s))
        for k, (name, color) in enumerate((('EEG', 'C2'), ('EOG', 'C4'), (CUE, 'C3'))):
            if name not in s:
                continue
            ax.plot(x + (k - 1) * 0.2, s[name], 'o', ms=4, color=color,
                    label=f'{name} (mean {s[name].mean():.3f})')
        ax.axhline(0.5, color='0.7', lw=1)
        labels = [f'{p}' if lat is None else f'{p}\n{lat[p]:.1f}s' for p in s.index]
        ax.set_xticks(x, labels, fontsize=6)
        ax.set_title(f'Rest: {rest}', fontsize=9)
        ax.legend(fontsize=7)
    axes[0].set_ylabel('Window AUC, dev runs')
    fig.text(0.5, 0.0, 'Subjects ordered by median start-tone-to-onset latency (below each id).',
             ha='center', fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out_dir / 'auc_by_subject.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main()

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.signal
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.metrics import roc_auc_score

from reach_or_cue.config import WEIGHT_BLOCK
from reach_or_cue.way import label_times, load_lifts, load_series, select_test_runs
from reach_or_cue.evaluation import C_GRID, make_model
from reach_or_cue.features import causal_filter
from reach_or_cue.online import sign_flip_p

# Covariance features.
F_BAND   = (8.0, 30.0) # Hz
ORDER    = 4
WINDOW   = 1.0         # s, ending at the decision time
SHRINK   = 'oas'
METRIC   = 'riemann'
FEATURES = 'EEG (Riemann)'


def main():
    parser = argparse.ArgumentParser(description='Riemannian tangent-space EEG baseline, nested '
                                                 'leave-one-series-out on WAY-EEG-GAL dev series.')
    parser.add_argument('data_root', help='folder holding P1, P2, ... subfolders')
    parser.add_argument('--participants', default='1,2,3,4,5,6,7,8,9,10,11,12')
    parser.add_argument('--out', default='riemann_out')
    parser.add_argument('--reference', help='baseline_auc_folds.csv with the EEG row to compare')
    parser.add_argument('--labels', choices=('dataset', 'audit'), default='dataset')
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pids = [int(p) for p in args.participants.split(',')]
    for pid in pids:
        run_participant(Path(args.data_root) / f'P{pid}', pid, out_dir, args.labels)
    if args.reference:
        compare(pids, out_dir, Path(args.reference))


def run_participant(pdir, pid, out_dir, labels):
    if (out_dir / f'folds_P{pid}.csv').exists():
        print(f'P{pid}: cached')
        return
    events    = load_lifts(pdir, pid, labels)
    test_runs = select_test_runs(events)
    runs      = sorted(int(r) for r in events['run'].unique() if r not in test_runs)

    # Covariances at labeled decision times.
    data = {}
    for run in runs:
        series = load_series(pdir, pid, run)
        eeg, emg = series['eeg'], series['emg']
        duration = min(len(eeg['sig']) / eeg['fs'], len(emg['sig']) / emg['fs'])
        ev       = events[events['run'] == run]
        t, label = label_times(duration, ev, 'matched')
        keep     = label >= 0
        data[run] = {'cov': _covariances(eeg, t[keep]), 'label': label[keep],
                     'block': int(ev['block'].iloc[0])}

    # Nested leave-one-series-out.
    rows = []
    for held in runs:
        train = [r for r in runs if r != held]
        inner = {c: [] for c in C_GRID}
        for val in train:
            fit = [r for r in train if r != val]
            ts  = TangentSpace(metric=METRIC).fit(_stack(data, fit, 'cov'))
            x_fit, x_val = ts.transform(_stack(data, fit, 'cov')), ts.transform(data[val]['cov'])
            y_fit, y_val = _stack(data, fit, 'label'), data[val]['label']
            for c in C_GRID:
                model = make_model(c).fit(x_fit, y_fit)
                inner[c].append(roc_auc_score(y_val, model.predict_proba(x_val)[:, 1]))
        means  = [np.mean(inner[c]) for c in C_GRID]
        c_best = C_GRID[int(np.argmax(means))]
        ts     = TangentSpace(metric=METRIC).fit(_stack(data, train, 'cov'))
        model  = make_model(c_best).fit(ts.transform(_stack(data, train, 'cov')),
                                        _stack(data, train, 'label'))
        score  = model.predict_proba(ts.transform(data[held]['cov']))[:, 1]
        y      = data[held]['label']
        rows.append({'participant': pid, 'held_series': held, 'features': FEATURES,
                     'series_type': ('weight' if data[held]['block'] == WEIGHT_BLOCK
                                     else 'surface/mixed'),
                     'auc': roc_auc_score(y, score), 'c_chosen': c_best,
                     'inner_auc': float(np.max(means)), 'n_iter': int(model[-1].n_iter_[0]),
                     'n_pos': int(y.sum()),
                     'n_rest': int((y == 0).sum())})
        print(f'  P{pid} S{held}: AUC {rows[-1]["auc"]:.3f}, C {c_best:g}', flush=True)
    pd.DataFrame(rows).to_csv(out_dir / f'folds_P{pid}.csv', index=False)
    print(f'P{pid}: series {runs}, test series {test_runs} untouched', flush=True)


def compare(pids, out_dir, reference):
    folds = pd.concat([pd.read_csv(out_dir / f'folds_P{p}.csv') for p in pids], ignore_index=True)
    folds.to_csv(out_dir / 'folds.csv', index=False)
    ref = pd.read_csv(reference)
    ref = ref[ref['participant'].isin(pids)]
    check = folds.merge(ref[ref['features'] == 'EEG'], on=['participant', 'held_series'],
                        suffixes=('', '_ref'))
    assert ((check['n_pos'] == check['n_pos_ref']).all()
            and (check['n_rest'] == check['n_rest_ref']).all())
    allf = pd.concat([folds, ref])
    subj = allf.groupby(['participant', 'features'])['auc'].mean().unstack()
    subj.to_csv(out_dir / 'subject_auc.csv')
    by_type = (allf.groupby(['series_type', 'participant', 'features'])['auc'].mean()
               .unstack('features'))
    by_type.to_csv(out_dir / 'subject_auc_by_series_type.csv')
    rows = []
    for a, b in ((FEATURES, 'EEG'), (FEATURES, 'EMG'), (FEATURES, 'EEG+EMG')):
        d = (subj[a] - subj[b]).to_numpy()
        rows.append({'comparison': f'{a} - {b}', 'n': len(d), 'mean_diff': d.mean(),
                     'n_positive': int((d > 0).sum()), 'p_two_sided': sign_flip_p(d)})
    tests = pd.DataFrame(rows)
    tests.to_csv(out_dir / 'paired_tests.csv', index=False)
    with pd.option_context('display.width', 200, 'display.float_format', '{:.3f}'.format):
        print(subj.to_string())
        print(subj.mean().to_string())
        print(by_type.groupby('series_type').mean().to_string())
        print(tests.to_string(index=False))


def _covariances(eeg, t):
    fs  = eeg['fs']
    car = eeg['sig'] - eeg['sig'].mean(axis=1, keepdims=True)
    sos = scipy.signal.butter(ORDER, F_BAND, btype='bandpass', fs=fs, output='sos')
    x   = causal_filter(sos, car)
    n   = int(round(WINDOW * fs))
    end = np.clip(np.round(t * fs).astype(int) + 1, n, len(x))
    win = np.stack([x[e - n:e].T for e in end])
    return Covariances(estimator=SHRINK).transform(win)


def _stack(data, runs, key):
    return np.concatenate([data[r][key] for r in runs])


if __name__ == '__main__':
    main()

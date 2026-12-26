import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from onset_gain.cli import add_dataset_args, add_holdout_arg, participants
from onset_gain.conditional import C_SIGNAL, conditional_select, logit_log_lik
from onset_gain.evaluation import block_ids
from onset_gain.features import eeg_features
from onset_gain.gain import load_scores
from onset_gain.ica import clean, load_cleaner
from onset_gain.runs import TEST, folds, held_out, load_runs
from onset_gain.slots import PRE_KEYS

# Signals per dataset: the EEG features, and on WAY the EMG features as the positive control.
SIGNALS = {'way': ('EEG', 'EMG'), 'thapa': ('EEG',), 'kueper': ('EEG',)}


def main():
    parser = argparse.ArgumentParser(description='Conditional feature model: the timing logit and '
                                                 'all features of a signal in one logistic '
                                                 'regression, against the two-stage gain.')
    add_dataset_args(parser)
    parser.add_argument('--scores', required=True,
                        help='information-gain fit folders, comma-separated, the first one wins '
                             '(on WAY the timing fit first)')
    parser.add_argument('--ica', required=True, help='folder holding cleaner_<pid>_<run>.npz')
    parser.add_argument('--out', default='conditional_out')
    parser.add_argument('--causal-sample', action='store_true',
                        help='features at the last sample at or before each grid point')
    add_holdout_arg(parser)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for pid in participants(args):
        fit_subject(args, pid, out_dir)


def fit_subject(args, pid, out_dir):
    path = out_dir / f'conditional_{pid}.csv'
    if path.exists():
        print(f'{pid}: cached')
        return
    signals = SIGNALS[args.dataset]
    arr     = load_scores(args.scores.split(','), pid)
    units   = load_runs(args.dataset, args.data_root, pid, args.events, args.labels,
                        args.causal_sample, args.holdout)
    runs    = sorted(units)
    assert all(np.array_equal(units[r]['t'], arr[f't|{r}']) for r in runs), 'grids differ'
    print(f'{pid}: loaded runs {runs}', flush=True)

    rows, losses, logits = [], [], {}
    for held, train in folds(runs, held_out(units)):
        feats = {}
        if 'EMG' in signals:
            feats['EMG'] = {r: units[r]['emg'].to_numpy() for r in runs}
        cleaner = load_cleaner(args.ica, pid, held)
        feats['EEG'] = {r: eeg_features(clean(units[r]['eeg'], cleaner, units[r]['eog']),
                                        units[r]['t'], causal=args.causal_sample).to_numpy()
                        for r in runs}
        for k in PRE_KEYS:
            for name in signals:
                if f'Time|{k}|{held}' not in arr or not (arr[f'lab|{k}|{held}'] == 1).any():
                    continue
                X, y, group, V, y_h = _rows(arr, feats[name], name, held, train, k)
                d, info, loss = conditional_select(X, y, group, V)
                logits[f'{name}|{k}|{held}'] = d
                cell = {'pid': pid, 'signal': name, 'key': k, 'held': held}
                rows.append({**cell, 'n_pos': int(y_h.sum()), 'n_neg': int((y_h == 0).sum()),
                             'll': logit_log_lik(y_h, d), **info})
                losses += [{**cell, 'c': c, 'loss': x} for c, x in zip(C_SIGNAL, loss)]
        print(f'  {pid} {held}: done', flush=True)

    # Held-out logits per signal, lead and unit, over the labeled points, for the gain split; the
    # fold table last, as it marks the participant done.
    np.savez(out_dir / f'logit_{pid}.npz', **logits)
    pd.DataFrame(losses).to_csv(out_dir / f'selection_{pid}.csv', index=False)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f'{pid}: done, test runs {"scored" if args.holdout == TEST else "untouched"}',
          flush=True)


def _rows(arr, X, name, held, train, k):
    # Training rows of the two-stage gain: labeled, outside the gaps of a single run, with a
    # finite strict timing and signal score. Inner groups: the runs, or the time blocks.
    xs, ys, gs = [], [], []
    for r in train:
        time = arr[f'blk|Time|{k}|{held}|{r}']
        score = arr[f'blk|{name}|{k}|{held}|{r}']
        keep = (arr[f'lab|{k}|{r}'] >= 0) & np.isfinite(time) & np.isfinite(score)
        if len(train) == 1:
            block, gap = block_ids(arr[f't|{r}'])
            keep &= ~gap
        else:
            block = np.full(len(time), r)
        xs.append(np.column_stack([time[keep], X[r][keep]]))
        ys.append(arr[f'lab|{k}|{r}'][keep])
        gs.append(block[keep])

    # Held-out rows: the timing logit of the outer fold and the features.
    y_h = arr[f'lab|{k}|{held}']
    keep = y_h >= 0
    V = np.column_stack([arr[f'Time|{k}|{held}'][keep], X[held][keep]])
    return np.vstack(xs), np.concatenate(ys).astype(int), np.concatenate(gs), V, y_h[keep]


if __name__ == '__main__':
    main()

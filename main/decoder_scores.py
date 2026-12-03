import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from reach_or_cue.cli import add_dataset_args, add_stage2_args, participants
from reach_or_cue.decoders import (DECODERS, decimation, decoder_input, fit_eegnet,
                                   fit_eegnet_inner, fit_xdawn, unmix, window_ends)
from reach_or_cue.evaluation import block_ids
from reach_or_cue.gain import gain_subject, main_mode
from reach_or_cue.ica import load_cleaner
from reach_or_cue.runs import load_runs
from reach_or_cue.slots import LABELS, slot_labels

# First-stage fitters per decoder.
FITTERS = {'xdawn': fit_xdawn, 'eegnet': fit_eegnet}


def main():
    parser = argparse.ArgumentParser(description='Lead-slot first-stage scores from xDAWN + '
                                                 'tangent space and EEGNet.')
    add_dataset_args(parser)
    parser.add_argument('--decoder', choices=tuple(DECODERS), required=True)
    parser.add_argument('--ica', required=True)
    parser.add_argument('--low', type=float, default=0.05, help='high-pass, Hz')
    parser.add_argument('--keys', default='-0.50,+0.00')
    parser.add_argument('--timing-from', help='information_gain folder with Time scores and labels')
    parser.add_argument('--out', required=True)
    parser.add_argument('--stage', choices=('fit', 'gain'), default='fit')
    parser.add_argument('--inner', action='store_true',
                        help='EEGNet with inner networks only: training runs scored out of '
                             'sample, held-out run scored by the mean inner logit')
    add_stage2_args(parser)
    args = parser.parse_args()
    assert not args.inner or args.decoder == 'eegnet', '--inner is for EEGNet'

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    args.scores = None
    for pid in participants(args):
        if args.stage == 'fit':
            fit_subject(args, pid, out_dir)
        if args.timing_from:
            gain_subject(args, pid, out_dir, force=True)


def fit_subject(args, pid, out_dir):
    cfg  = DECODERS[args.decoder]
    keys = tuple(args.keys.split(','))
    # A key counts as done only once the subject's log is written at the end of a full pass.
    path = out_dir / f'oos_{pid}.npz'
    log_path = out_dir / f'log_{pid}.csv'
    done = set(pd.read_csv(log_path, dtype={'key': str})['key']) if log_path.exists() else set()
    old  = dict(np.load(path)) if path.exists() and done else {}
    todo = [k for k in keys if k not in done]
    if not todo:
        print(f'{pid}: cached')
        return
    units = load_runs(args.dataset, args.data_root, pid, args.events, args.labels)
    runs  = sorted(units)
    print(f'{pid}: loaded runs {runs}, keys {todo}', flush=True)

    # Labels; causal band-pass and anti-alias filter of the referenced EEG at the native rate.
    arrays, logs = dict(old), []
    for r in runs:
        arrays[f't|{r}'] = units[r]['t']
        for k in todo:
            arrays[f'lab|{k}|{r}'] = slot_labels(units[r]['t'], units[r]['moves'],
                                                 units[r]['rs'], *LABELS[k])[0]
    fs   = units[runs[0]]['eeg']['fs']
    assert all(units[r]['eeg']['fs'] == fs for r in runs), 'runs differ in sampling rate'
    step = decimation(fs, cfg)
    filt = {}
    for r in runs:
        car     = load_cleaner(args.ica, pid, r)['car']
        filt[r] = decoder_input(units[r]['eeg'], args.low, cfg, car)
        units[r]['eeg'] = None
    ends = {r: window_ends(units[r]['t'], fs) for r in runs}

    strict = main_mode(args) == 'strict'
    for held in runs:
        train = [r for r in runs if r != held]
        cl    = load_cleaner(args.ica, pid, held)
        sig   = {r: unmix(filt[r], cl) for r in runs}
        if len(train) == 1:
            arrays[f'gap|{held}|{train[0]}'] = block_ids(units[train[0]]['t'])[1]
        for k in todo:
            y = {r: arrays[f'lab|{k}|{r}'] for r in runs}
            if not any((y[r] == 1).any() for r in train):
                continue
            t0 = time.time()
            fit = fit_eegnet_inner if args.inner else FITTERS[args.decoder]
            out = fit(sig, ends, y, units, train, held, step, cfg, strict)
            s_held, s_blk, info = out[:3]
            for key, v in (out[3] if len(out) > 3 else {}).items():
                key = key.format(k=k)
                arrays[key] = arrays[key] | v if key.startswith('gap|') and key in arrays else v
            arrays[f'{cfg["name"]}|{k}|{held}'] = s_held.astype(np.float32)
            for r, s in s_blk.items():
                arrays[f'blk|{cfg["name"]}|{k}|{held}|{r}'] = s.astype(np.float32)
            keep = y[held] >= 0
            auc = (roc_auc_score(y[held][keep], s_held[keep])
                   if 0 < y[held][keep].sum() < keep.sum() else np.nan)
            logs.append({'pid': pid, 'held': held, 'key': k, 'auc': auc,
                         'seconds': time.time() - t0, **info})
            print(f'  {pid} {held} {k}: auc {auc:.3f} ({time.time() - t0:.0f} s) {info}',
                  flush=True)
        np.savez_compressed(path, **arrays)
    prev = pd.read_csv(log_path, dtype={'key': str}) if log_path.exists() else None
    pd.concat([prev, pd.DataFrame(logs)]).to_csv(log_path, index=False)
    print(f'{pid}: done, test runs untouched', flush=True)


if __name__ == '__main__':
    main()

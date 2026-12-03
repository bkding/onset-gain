import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.signal
from sklearn.metrics import roc_auc_score

from reach_or_cue.cli import participants
from reach_or_cue.decoders import (AA_ORDER, BP_ORDER, DECODERS, fit_eegnet, fit_eegnet_inner,
                                   fit_xdawn)
from reach_or_cue.features import causal_filter
from reach_or_cue.gain import gain_subject
from reach_or_cue.ica import load_cleaner
from reach_or_cue.slots import C_STAGE2, LABELS, LOADERS, block_ids, slot_labels

# First-stage fitters per decoder.
FITTERS = {'xdawn': fit_xdawn, 'eegnet': fit_eegnet}


def main():
    parser = argparse.ArgumentParser(description='Lead-slot first-stage scores from xDAWN + '
                                                 'tangent space and EEGNet.')
    parser.add_argument('dataset', choices=('way', 'thapa', 'kueper'))
    parser.add_argument('data_root')
    parser.add_argument('--decoder', choices=tuple(DECODERS), required=True)
    parser.add_argument('--events', help='Thapa events folder or Kueper split.csv')
    parser.add_argument('--participants')
    parser.add_argument('--ica', required=True)
    parser.add_argument('--low', type=float, default=0.05, help='high-pass, Hz')
    parser.add_argument('--keys', default='-0.50,+0.00')
    parser.add_argument('--labels', default=None)
    parser.add_argument('--timing-from', help='information_gain folder with Time scores and labels')
    parser.add_argument('--out', required=True)
    parser.add_argument('--stage', choices=('fit', 'gain'), default='fit')
    parser.add_argument('--inner', action='store_true',
                        help='EEGNet with inner networks only: training runs scored out of '
                             'sample, held-out run scored by the mean inner logit')
    parser.add_argument('--stage2-c', type=float, default=C_STAGE2, help='second-stage C')
    parser.add_argument('--main-mode', choices=('loose', 'strict'),
                        help='second-stage main mode (default per dataset)')
    parser.add_argument('--score-clip', action='store_true',
                        help='second stage: clip first-stage scores to the training range')
    args = parser.parse_args()
    assert not args.inner or args.decoder == 'eegnet', '--inner is for EEGNet'

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for pid in participants(args):
        if args.stage == 'fit':
            fit_subject(args, pid, out_dir)
        if args.timing_from:
            args.scores, args.signals, args.mrcp_low, args.inject = None, None, None, 0.0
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
    units = LOADERS[args.dataset](args, pid)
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
    step = int(round(fs / cfg['fs']))
    assert abs(fs / step - cfg['fs']) < 1e-9, f'{fs} Hz is not an integer multiple'
    sos_bp = scipy.signal.butter(BP_ORDER, (args.low, cfg['hi']), btype='bandpass', fs=fs,
                                 output='sos')
    sos_aa = scipy.signal.butter(AA_ORDER, cfg['aa'], btype='lowpass', fs=fs, output='sos')
    filt, car = {}, None
    for r in runs:
        cl  = load_cleaner(args.ica, pid, r)
        car = cl['car']
        x   = units[r]['eeg']['sig']
        x   = x - x.mean(axis=1, keepdims=True) if car else x
        filt[r] = causal_filter(sos_aa, causal_filter(sos_bp, x)).astype(np.float32)
        units[r]['eeg'] = None
    ends = {r: np.floor(units[r]['t'] * fs + 1e-9).astype(int) for r in runs}

    strict_keys = tuple(LABELS) if args.dataset == 'kueper' else ()
    for held in runs:
        train = [r for r in runs if r != held]
        A     = load_cleaner(args.ica, pid, held)['A'].astype(np.float32)
        sig   = {r: filt[r] @ A.T for r in runs}
        if len(train) == 1:
            arrays[f'gap|{held}|{train[0]}'] = block_ids(units[train[0]]['t'])[1]
        for k in todo:
            y = {r: arrays[f'lab|{k}|{r}'] for r in runs}
            if not any((y[r] == 1).any() for r in train):
                continue
            t0 = time.time()
            fit = fit_eegnet_inner if getattr(args, 'inner', False) else FITTERS[args.decoder]
            out = fit(sig, ends, y, units, train, held, step, cfg, k in strict_keys)
            s_held, s_blk, info = out[:3]
            if len(out) > 3:
                arrays.update({key.format(k=k): v for key, v in out[3].items()})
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
    log_path = out_dir / f'log_{pid}.csv'
    prev = pd.read_csv(log_path, dtype={'key': str}) if log_path.exists() else None
    pd.concat([prev, pd.DataFrame(logs)]).to_csv(log_path, index=False)
    print(f'{pid}: done, test runs untouched', flush=True)


# First-stage fitters per decoder.


if __name__ == '__main__':
    main()

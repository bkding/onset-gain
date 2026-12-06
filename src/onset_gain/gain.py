from pathlib import Path

import numpy as np
import pandas as pd

from .slots import (C_STAGE2, auc_or_nan, base_log_lik, clip_counts, log_lik, stage2_fit,
                    stage2_logp)

# Comparisons: name -> (base inputs, added inputs).
COMPARISONS = {'Time|-':         ((), ('Time',)),
               'EEG|Time':       (('Time',), ('EEG',)),
               'EEG-noICA|Time': (('Time',), ('EEG-noICA',)),
               'EMG|Time':       (('Time',), ('EMG',)),
               'EEG+EMG|Time':   (('Time',), ('EEG+EMG',)),
               'EEG|Time+EMG':   (('Time', 'EMG'), ('EEG',)),
               'EOG|Time':       (('Time',), ('EOG',)),
               'xDAWN|Time':     (('Time',), ('xDAWN',)),
               'EEGNet|Time':    (('Time',), ('EEGNet',))}

# Second stage: main mode per dataset; strict values are kept everywhere as a leak check.
MAIN_MODE = {'way': 'loose', 'thapa': 'loose', 'kueper': 'strict'}

# Held-out values outside the second-stage training range, with --score-clip only.
CLIP_COLS = ('pid', 'key', 'comparison', 'mode', 'held', 'stage', 'column', 'n', 'n_low', 'n_high',
             'frac_low', 'frac_high', 'lo', 'hi')


def gain_subject(args, pid, out_dir, force=False):
    path = out_dir / f'gain_{pid}.csv'
    if path.exists() and not force:
        return
    more = args.scores.split(',') if args.scores else []
    arr  = load_scores([out_dir] + ([args.timing_from] if args.timing_from else []) + more, pid)
    runs = sorted({int(k.split('|')[1]) for k in arr if k.startswith('t|')})
    keys = sorted({k.split('|')[1] for k in arr if k.startswith('lab|')})
    rows, cal_rows = [], []
    clip = [] if args.score_clip else None
    for k in keys:
        for name, (base, added) in COMPARISONS.items():
            models = base + added
            if not all(any(f'{m}|{k}|{r}' in arr for r in runs) for m in models):
                continue
            for mode in ('loose', 'strict'):
                if mode == 'strict' and not all(any(key.startswith(f'blk|{m}|{k}|') for key in arr)
                                                for m in models):
                    continue
                calib = {} if name == 'Time|-' and mode == main_mode(args) else None
                rows += gain_rows(arr, runs, k, name, base, added, mode, pid, calib,
                                  args.stage2_c, clip)
                if calib:
                    cal_rows.append(pd.DataFrame({'pid': pid, 'key': k, 'p': calib['p'],
                                                  'y': calib['y']}))
    rows = [{**r, 'main': r['mode'] == main_mode(args)} for r in rows]
    pd.DataFrame(rows).to_csv(path, index=False)
    if cal_rows:
        pd.concat(cal_rows).to_csv(out_dir / f'calib_{pid}.csv.gz', index=False)
    if clip is not None:
        pd.DataFrame(clip, columns=CLIP_COLS).to_csv(out_dir / f'clip_{pid}.csv', index=False)


def gain_rows(arr, runs, k, name, base, added, mode, pid, calib=None, c2=C_STAGE2, clip=None):
    # Clip flags for the non-Time inputs, only with a clip list.
    flags = None if clip is None else [m != 'Time' for m in base + added]
    rows  = []
    for held in runs:
        need = [f'{m}|{k}|{held}' for m in base + added] + [f'lab|{k}|{held}']
        if not all(n in arr for n in need):
            continue
        y_h = arr[f'lab|{k}|{held}']
        keep_h = y_h >= 0
        if (y_h[keep_h] == 1).sum() == 0:
            continue
        Z_tr, y_tr = stage2_train(arr, runs, held, k, base + added, mode)
        if Z_tr is None or y_tr.sum() == 0:
            continue
        nb    = len(base)
        Z_h   = np.column_stack([arr[f'{m}|{k}|{held}'][keep_h] for m in base + added])
        y_hk  = y_h[keep_h]
        if nb == 0:
            ll0 = base_log_lik(y_tr, y_hk)
            s0  = np.zeros(len(y_hk))
        else:
            f0  = stage2_fit(Z_tr[:, :nb], y_tr, c2, None if flags is None else flags[:nb])
            l1, l0, s0 = stage2_logp(f0, Z_h[:, :nb])
            ll0 = log_lik(y_hk, l1, l0)
        f1 = stage2_fit(Z_tr, y_tr, c2, flags)
        l1, l0, s1 = stage2_logp(f1, Z_h)
        ll1 = log_lik(y_hk, l1, l0)
        if clip is not None:
            info = (pid, k, name, mode, held)
            if nb:
                clip += _clip_rows(info, 'M0', f0, Z_h[:, :nb], base + added)
            clip += _clip_rows(info, 'M1', f1, Z_h, base + added)
        if calib is not None:
            calib.setdefault('p', []).extend(np.exp(l1))
            calib.setdefault('y', []).extend(y_hk)
        n_trials = _n_trials(y_h)
        rows.append({'pid': pid, 'key': k, 'comparison': name, 'mode': mode, 'held': held,
                     'll0': ll0, 'll1': ll1, 'n_trials': n_trials,
                     'n_pos': int(y_hk.sum()), 'n_neg': int((y_hk == 0).sum()),
                     'auc0': auc_or_nan(y_hk, s0) if nb else 0.5, 'auc1': auc_or_nan(y_hk, s1),
                     'coef_added': float(f1[0].coef_[0, -1] / f1[2][-1]),
                     'coef_added_std': float(f1[0].coef_[0, -1]),
                     'auc_signal': auc_or_nan(y_hk, Z_h[:, -1])})
    return rows


def stage2_train(arr, runs, held, k, models, mode):
    # Out-of-sample values on the training runs (loose), or block values inside the fold (strict).
    Zs, ys = [], []
    for r in runs:
        if r == held:
            continue
        if mode == 'loose':
            keys = [f'{m}|{k}|{r}' for m in models]
        else:
            keys = [f'blk|{m}|{k}|{held}|{r}' for m in models]
        if not all(x in arr for x in keys) or f'lab|{k}|{r}' not in arr:
            continue
        y    = arr[f'lab|{k}|{r}']
        keep = y >= 0
        if mode == 'strict' and f'gap|{held}|{r}' in arr:
            keep &= ~arr[f'gap|{held}|{r}']
        Z = np.column_stack([arr[x][keep] for x in keys]).astype(float)
        ok = np.isfinite(Z).all(axis=1)
        Zs.append(Z[ok])
        ys.append(y[keep][ok])
    if not Zs:
        return None, None
    return np.vstack(Zs), np.concatenate(ys).astype(int)


def main_mode(args):
    return args.main_mode or MAIN_MODE[args.dataset]


def load_scores(dirs, pid):
    # Arrays of several fit folders: the first folder's value per key, gap masks joined.
    arr = {}
    for d in dirs:
        z = np.load(Path(d) / f'oos_{pid}.npz')
        for key in z.files:
            if key.startswith('gap|') and key in arr:
                arr[key] = arr[key] | z[key]
            else:
                arr.setdefault(key, z[key])
    return arr


def _clip_rows(info, stage, fit, Z, models):
    return [info + (stage, models[j], n, n_lo, n_hi, n_lo / n if n else np.nan,
                    n_hi / n if n else np.nan, lo, hi)
            for j, n, n_lo, n_hi, lo, hi in clip_counts(fit, Z)]


def _n_trials(y):
    # Positive slots come in runs of consecutive points, one run per trial.
    pos = np.flatnonzero(y == 1)
    return 0 if len(pos) == 0 else int(1 + np.sum(np.diff(pos) > 1))

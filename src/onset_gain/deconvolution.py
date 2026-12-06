import numpy as np
import scipy.signal
import scipy.sparse

from .config import SIM_CUE_LAG, SIM_DETECT, SIM_JITTER, SIM_MOV_LAG

# FIR windows relative to each event: (start, end).
FIR = {'led':        (-0.5, 1.5),
       'hand_start': (-1.5, 1.0),
       'lift_off':   (-0.5, 1.0),
       'replace':    (-0.5, 1.0),
       'hand_stop':  (-0.5, 1.0),
       'led_off':    (-0.5, 1.0)} # s

# Main regressors.
MAIN = ('led', 'hand_start')

# Hand-start kernel split at movement onset.
SPLIT = 'hand_start'

# Detector scores.
SCORE_FS = 20.0 # Hz
P_CLIP   = 1e-6

# EEG channels.
CHANNELS = {'central': ('Cz', 'C3', 'C4'), 'occipital': ('O1', 'Oz', 'O2')}
EEG_FS   = 50.0 # Hz

# Excluded trials: span dropped from the cue to after the movement.
EXCL_SPAN = (-0.5, 1.0) # s

# Kernel baseline for display, and the mean amplitude around onset.
KERNEL_BASE = 0.25          # s, first part of each FIR window
AMP_SPAN    = (-0.2, 0.15)  # s

# Simulated scores.
SIM_REPS  = 20
SIM_WIDTH = 0.15 # s, Gaussian SD
SIM_R2    = 0.01 # minimum signal fraction of variance
SIM_PASS  = 0.9  # fraction of correct attributions to count as identifiable


def fir_lags(window, fs):
    return np.arange(int(round(window[0] * fs)), int(round(window[1] * fs)) + 1)


def design(n, fs, t0, events, windows=FIR):
    rows, cols, blocks, start = [], [], {}, 0
    for name, window in windows.items():
        k  = fir_lags(window, fs)
        ev = np.asarray(events[name], float)
        ev = np.round((ev[np.isfinite(ev)] - t0) * fs).astype(int)
        r  = ev[:, None] + k[None, :]
        c  = np.broadcast_to(np.arange(start, start + len(k)), r.shape)
        ok = (r >= 0) & (r < n)
        rows.append(r[ok])
        cols.append(c[ok])
        blocks[name] = np.arange(start, start + len(k))
        start += len(k)
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    X = scipy.sparse.csc_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, start))
    return X, blocks


def prepare(X):
    m = np.asarray(X.mean(axis=0)).ravel()
    return {'X': X, 'm': m, 'XtX': (X.T @ X).toarray() - X.shape[0] * np.outer(m, m)}


def held_out_r2(prep, ys, cols):
    # Pooled leave-one-series-out R2, one value per signal column.
    runs  = list(prep)
    xtx   = {r: prep[r]['XtX'][np.ix_(cols, cols)] for r in runs}
    xty   = {r: prep[r]['X'][:, cols].T @ ys[r] for r in runs}
    total = (sum(xtx.values()), sum(xty.values()))
    sse = sst = 0.0
    for h in runs:
        beta = _solve(total[0] - xtx[h], total[1] - xty[h])
        pred = prep[h]['X'][:, cols] @ beta - prep[h]['m'][cols] @ beta
        sse  = sse + ((ys[h] - pred) ** 2).sum(axis=0)
        sst  = sst + (ys[h] ** 2).sum(axis=0)
    return 1 - sse / sst


def shares(prep, ys, blocks):
    every = np.arange(sum(len(b) for b in blocks.values()))
    r2 = {'full': held_out_r2(prep, ys, every)}
    for name in MAIN:
        r2[f'no_{name}'] = held_out_r2(prep, ys, np.setdiff1d(every, blocks[name]))
    r2['no_main'] = held_out_r2(prep, ys, np.setdiff1d(every, np.concatenate([blocks[n]
                                                                             for n in MAIN])))
    return r2


def split_shares(prep, ys, blocks, fs):
    every = np.arange(sum(len(b) for b in blocks.values()))
    lags  = fir_lags(FIR[SPLIT], fs)
    parts = {'pre': blocks[SPLIT][lags < 0], 'post': blocks[SPLIT][lags >= 0]}
    return {f'no_hand_{k}': held_out_r2(prep, ys, np.setdiff1d(every, v)) for k, v in parts.items()}


def condition(prep):
    xtx = sum(p['XtX'] for p in prep.values())
    ev  = np.linalg.eigvalsh(xtx)
    tol = ev.max() * len(ev) * np.finfo(float).eps
    return {'cond': float(np.sqrt(ev.max() / ev.min())) if ev.min() > tol else np.inf,
            'n_cols': len(ev), 'rank': int((ev > tol).sum())}


def kernels(prep, ys):
    xtx = sum(p['XtX'] for p in prep.values())
    xty = sum(prep[r]['X'].T @ ys[r] for r in prep)
    return _solve(xtx, xty)


def collinearity(prep, target, source):
    # Mean R2 of each target column regressed on the source block.
    xtx = sum(p['XtX'] for p in prep.values())
    s   = np.linalg.pinv(xtx[np.ix_(source, source)])
    r2  = []
    for a in target:
        if xtx[a, a] <= 0:
            continue
        c = xtx[source, a]
        r2.append(c @ s @ c / xtx[a, a])
    return float(np.mean(r2))


def simulate_scores(rng, pid, prep, ys, scores, events, runs, blocks, frac, keep, split=False):
    # AR(1) noise matched to the real EEG score, signal at the real held-out R2.
    real = np.concatenate([ys[r][:, 0] for r in runs])
    sd   = real.std()
    phi  = np.mean([np.corrcoef(ys[r][:-1, 0], ys[r][1:, 0])[0, 1] for r in runs])
    rows = []
    for kind in ('cue-locked', 'movement-locked'):
        bumps = {}
        for run in runs:
            t  = scores[f't|{run}']
            ev = events[events['run'] == run]
            bumps[run] = np.empty((len(t), SIM_REPS))
            for rep in range(SIM_REPS):
                if kind == 'cue-locked':
                    tau = ev['led_on'].to_numpy() + SIM_CUE_LAG
                else:
                    tau = ev['hand_start'].to_numpy() - SIM_MOV_LAG
                tau = tau + rng.normal(0, SIM_JITTER, len(tau))
                tau = tau[rng.random(len(tau)) < SIM_DETECT]
                bumps[run][:, rep] = np.exp(-0.5 * ((t[:, None] - tau[None, :]) /
                                                    SIM_WIDTH) ** 2).sum(axis=1)
        bumps = {run: b[keep[run]] for run, b in bumps.items()}
        amp   = np.sqrt(frac) * sd / np.concatenate(list(bumps.values())).std()
        sims  = {run: center(amp * b + np.column_stack([_ar1(rng, len(b), phi,
                                                             np.sqrt(1 - frac) * sd)
                                                        for _ in range(SIM_REPS)]))
                 for run, b in bumps.items()}
        r2 = shares(prep, sims, blocks)
        if split:
            r2.update(split_shares(prep, sims, blocks, SCORE_FS))
        for rep in range(SIM_REPS):
            row = {'pid': pid, 'kind': kind, 'rep': rep, 'r2_full': r2['full'][rep],
                   'd_led': r2['full'][rep] - r2['no_led'][rep],
                   'd_hand': r2['full'][rep] - r2['no_hand_start'][rep]}
            if split:
                row['d_hand_pre']  = r2['full'][rep] - r2['no_hand_pre'][rep]
                row['d_hand_post'] = r2['full'][rep] - r2['no_hand_post'][rep]
            rows.append(row)
    return rows


def split_row(pid, name, r2, j):
    full = r2['full'][j]
    row  = {'pid': pid, 'signal': name, 'r2_full': full, 'd_led': full - r2['no_led'][j],
            'd_hand': full - r2['no_hand_start'][j], 'd_hand_pre': full - r2['no_hand_pre'][j],
            'd_hand_post': full - r2['no_hand_post'][j], 'd_main': full - r2['no_main'][j]}
    row['d_shared'] = row['d_main'] - row['d_led'] - row['d_hand']
    return row


def center(y):
    return y - y.mean(axis=0)


def logit(p):
    p = np.clip(p, P_CLIP, 1 - P_CLIP)
    return np.log(p / (1 - p))


def _solve(a, b):
    return np.linalg.lstsq(a, b, rcond=None)[0]


def _ar1(rng, n, phi, sd):
    e = rng.normal(0, sd * np.sqrt(1 - phi ** 2), n)
    return scipy.signal.lfilter([1.0], [1.0, -phi], e)

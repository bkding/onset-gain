from math import lgamma

import numpy as np

from .config import STEP
from .gain import _n_trials, stage2_train
from .kueper import since_push
from .runs import TEST, pseudo_runs
from .slots import log_lik, stage2_fit, stage2_logp
from .timing import state_between, time_since, time_since_on

# Binnings: name -> (width, shift), ms; w50 is the main one.
BINNINGS = {'w50': (50, 0), 'w25': (25, 0), 'w50s25': (50, 25)}


def split_rows(ds, pid, signal, arr, ev, units, base, added, keys, c2, mode, clip, cache,
               logits=None):
    # Fold rows of one signal: every lead, unit split and binning; the clock cached per unit. With
    # logits (lead|unit -> held-out logits), M1 is the model they give and M0 is refitted as usual.
    runs  = sorted({int(x.split('|')[1]) for x in arr if x.startswith('t|')})
    flags = [m != 'Time' for m in base + added] if clip else None
    rows  = []
    for held in units:
        t = arr[f't|{held}']
        if held not in cache:
            state, kk, tau, dev = clock(ds, ev[held], t)
            grid = float(np.max(np.abs(np.diff(t) - STEP), initial=0.0))
            cache[held] = (state, kk, tau, dev, grid, abs(t[0] - ev[held]['t0']))
        state, kk, tau, dev, grid, t0_dev = cache[held]
        for k in keys:
            f = refit(arr, runs, k, base, added, held, flags, c2, mode)
            if f is not None and logits is not None:
                f = logit_model(f, logits.get(f'{k}|{held}'))
            if f is None:
                continue
            lab = arr[f'lab|{k}|{held}']
            bad, n_runs = alignment(t, lab, float(k), ev[held]['onsets'])
            keep, y = f['keep'], f['y']
            for name, (w, s) in BINNINGS.items():
                sid = strata(state, kk, tau, w, s)
                lay = layout(sid[keep])
                when0, which0 = split_terms(y, f['m0'][2], f['m0'][1], lay)
                when1, which1 = split_terms(y, f['m1'][2], f['m1'][1], lay)
                rows.append({'dataset': ds, 'pid': pid, 'signal': signal, 'key': k,
                             'held': held, 'binning': name, 'n_trials': f['n_trials'],
                             'n_pos': int(y.sum()), 'n_neg': int((y == 0).sum()),
                             'll0': f['ll0'], 'll1': f['ll1'], 'when0': when0,
                             'which0': which0, 'when1': when1, 'which1': which1,
                             'whichU': uniform_which(y, lay), **coverage(y, lay),
                             'dup': duplicates(sid[keep], kk[keep]), 'tau_dev': dev,
                             'grid_dev': grid, 't0_dev': t0_dev, 'align_bad': bad,
                             'align_runs': n_runs, 'len_ok': len(lab) == len(t)})
    return rows


def refit(arr, runs, k, base, added, held, flags, c2, mode):
    # Second stage refit as in gain_rows; None where gain_rows skips the fold.
    need = [f'{m}|{k}|{held}' for m in base + added] + [f'lab|{k}|{held}']
    if not all(n in arr for n in need):
        return None
    y_h  = arr[f'lab|{k}|{held}']
    keep = y_h >= 0
    if (y_h[keep] == 1).sum() == 0:
        return None
    Z_tr, y_tr = stage2_train(arr, runs, held, k, base + added, mode)
    if Z_tr is None or y_tr.sum() == 0:
        return None
    nb  = len(base)
    Z_h = np.column_stack([arr[f'{m}|{k}|{held}'][keep] for m in base + added])
    y   = y_h[keep].astype(int)
    f0  = stage2_fit(Z_tr[:, :nb], y_tr, c2, None if flags is None else flags[:nb])
    f1  = stage2_fit(Z_tr, y_tr, c2, flags)
    m0, m1 = stage2_logp(f0, Z_h[:, :nb]), stage2_logp(f1, Z_h)
    return {'keep': keep, 'y': y, 'm0': m0, 'm1': m1, 'n_trials': _n_trials(y_h),
            'll0': log_lik(y, m0[0], m0[1]), 'll1': log_lik(y, m1[0], m1[1])}


def logit_model(f, d):
    # A refit with M1 replaced by held-out logits over the same points; None without them.
    if d is None:
        return None
    if len(d) != len(f['y']):
        raise ValueError(f'{len(d)} logits for {len(f["y"])} labeled points')
    m1 = (-np.logaddexp(0, -d), -np.logaddexp(0, d), d)
    return {**f, 'm1': m1, 'll1': log_lik(f['y'], m1[0], m1[1])}


def split_units(arr, holdout, pid):
    # Runs to split: the held-out units with a holdout, else every run in turn.
    runs = sorted({int(x.split('|')[1]) for x in arr if x.startswith('t|')})
    held = [r for r in runs if f'holdout|{r}' in arr]
    if not holdout and held:
        raise ValueError(f'{pid}: scores hold out runs {held}; pass --holdout')
    if holdout and not held:
        raise ValueError(f'{pid}: no held-out runs')
    if holdout not in (None, TEST) and set(held) != pseudo_runs(holdout, pid):
        raise ValueError(f'{pid}: held-out runs {held} differ from {holdout}')
    return held or runs


def check_units(pid, units, dev, test_runs):
    # Runs to split must be dev runs, or exactly the test runs at unblinding.
    dev, test_runs = {int(r) for r in dev}, {int(r) for r in test_runs}
    if test_runs and set(units) != test_runs:
        raise ValueError(f'{pid}: held-out runs {units} are not the test runs {sorted(test_runs)}')
    if not set(units) <= dev | test_runs:
        raise ValueError(f'{pid}: no events for runs {sorted(set(units) - dev - test_runs)}')


def clock(ds, e, t):
    # State, anchor and time since it per grid point, with the largest gap to the package features.
    if ds == 'kueper':
        k, tau = _anchor(t, e['push'])
        ref    = since_push(t, e['mk'])
        dev    = np.max(np.abs(ref - tau)[k >= 0], initial=0.0)
        return np.zeros(len(t), int), k, tau, dev
    state          = state_between(t, e['on'], e['off']).astype(int)
    k_on, tau_on   = _anchor(t, e['on'])
    k_off, tau_off = _anchor(t, e['off'])
    if np.any(state.astype(bool) & (k_on < 0)):
        raise ValueError('on state before any on event')
    tf_on, _ = time_since_on(t, e['on'], e['off'])
    tf_off   = time_since(t, e['off'], 0.0)
    on       = state == 1
    dev = max(np.max(np.abs(tf_on - tau_on)[on], initial=0.0),
              np.max(np.abs(tf_off - tau_off)[~on & (k_off >= 0)], initial=0.0))
    return state, np.where(on, k_on, k_off), np.where(on, tau_on, tau_off), dev


def strata(state, k, tau, width, shift):
    # Stratum key per grid point; points before the first anchor are each their own stratum.
    us  = np.rint(np.where(k >= 0, tau, 0.0) * 1e6).astype(np.int64)
    b   = (us + shift * 1000) // (width * 1000)
    own = -1 - np.arange(len(k), dtype=np.int64)
    return np.where(k >= 0, state.astype(np.int64) * 10**9 + b, own)


def layout(sid):
    # Sorted order and the bounds of each stratum.
    order  = np.argsort(sid, kind='stable')
    s      = sid[order]
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    ends   = np.r_[starts[1:], len(s)]
    return order, starts, ends


def log_esp(eta, k):
    # log e_0..e_k of exp(eta): elementary symmetric polynomials of the odds.
    e = np.full(k + 1, -np.inf)
    e[0] = 0.0
    for x in eta:
        e[1:] = np.logaddexp(e[1:], e[:-1] + x)
    return e


def split_terms(y, d, l0, lay):
    # "When" and "which" log-likelihood of one model (nats); they add up to its log-likelihood.
    order, starts, ends = lay
    yy, dd = y[order], d[order]
    kk     = np.add.reduceat(yy, starts) if len(yy) else np.zeros(0, int)
    log_e  = 0.0
    for a, b, k in zip(starts[kk > 0], ends[kk > 0], kk[kk > 0]):
        log_e += log_esp(dd[a:b], int(k))[int(k)]
    return float(l0.sum() + log_e), float(d[y == 1].sum() - log_e)


def uniform_which(y, lay):
    # "Which" term of a model that cannot tell trials apart within a stratum.
    order, starts, ends = lay
    kk = np.add.reduceat(y[order], starts) if len(y) else np.zeros(0, int)
    nn = ends - starts
    return -float(sum(lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)
                      for n, k in zip(nn[kk > 0], kk[kk > 0])))


def coverage(y, lay):
    # Positives, sum of stratum sizes over positives, ceiling sum and positives alone in a stratum.
    order, starts, ends = lay
    kk = np.add.reduceat(y[order], starts) if len(y) else np.zeros(0, int)
    nn = ends - starts
    m  = kk > 0
    return {'n_strata_pos': int(m.sum()), 'n_sum': int((kk * nn).sum()),
            'ceil_sum': float((kk[m] * (1 - 1 / nn[m])).sum()), 'n_single': int(kk[nn == 1].sum())}


def duplicates(sid, k):
    # Grid points sharing a stratum with another point of the same anchor (same trial).
    real = k >= 0
    pair = np.c_[sid[real], k[real]]
    return int(len(pair) - len(np.unique(pair, axis=0)))


def alignment(t, lab, u, onsets):
    # Positive runs of the stored labels without a valid onset where the slot rule puts it.
    pos = np.flatnonzero(lab == 1)
    if len(pos) == 0:
        return 0, 0
    runs = np.split(pos, np.flatnonzero(np.diff(pos) > 1) + 1)
    m    = int(round(u / STEP))
    bad  = 0
    for r in runs:
        t_it = t[r[-1]] - (m - 1) * STEP
        ok   = (onsets > t_it - STEP - 1e-9) & (onsets <= t_it + 1e-9)
        bad += int(len(r) != 2 or not ok.any())
    return bad, len(runs)


def _anchor(t, times):
    # Index of the latest event at or before t, and the time since it; -1 and nan before the first.
    times = np.sort(np.asarray(times, float)[np.isfinite(times)])
    k     = np.searchsorted(times, t, side='right') - 1
    tau   = np.full(len(t), np.nan)
    if len(times):
        tau[k >= 0] = t[k >= 0] - times[k[k >= 0]]
    return k, tau

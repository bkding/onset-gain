import itertools

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from .config import (MIN_RT, PRE_CUE, REFRACTORY, SEARCH, SIM_CUE_LAG, SIM_DETECT, SIM_JITTER,
                     SIM_MOV_LAG, STEP, STOP_GUARD, TARGET_FP, WINDOWS)
from .evaluation import make_model

# Timer delay grid.
D_GRID = np.round(np.arange(0.0, 1.5001, 0.005), 4) # s

# Logistic slope solver.
LOGIT_ITER = 50
LOGIT_TOL  = 1e-8

# Threshold search.
THR_QUANTILES = 1 - np.logspace(np.log10(5e-5), np.log10(0.5), 160)
STOP_FP       = 3.0 # x target, end of downward scan
STOP_RUN      = 3   # consecutive candidates above STOP_FP

# Rate-matched random references per detector.
N_RANDOM = 100


def detect_events(t, score, thr):
    above = score >= thr
    edges = np.flatnonzero(above & ~np.r_[False, above[:-1]])
    return refractory(t[edges])


def refractory(times):
    keep, last = [], -np.inf
    for x in times:
        if x - last >= REFRACTORY:
            keep.append(x)
            last = x
    return np.array(keep)


def random_events(rng, rate, t0, t1):
    n = rng.poisson(rate * (t1 - t0) / 60)
    return refractory(np.sort(rng.uniform(t0, t1, n)))


def prep_windows(ev, t, pre, post, cue_guard=None):
    start = ev['hand_start']
    if 'hand_start_dataset' in ev:
        start = start.fillna(np.minimum(ev['led_on'], ev['hand_start_dataset']))
    valid = ev.assign(mask_start=start)[start.notna()].sort_values('mask_start')
    use   = valid[valid['hand_start'].notna() & (valid['rt'] >= MIN_RT)]

    # Merged motion masks, excluded trials included.
    lo = (valid['mask_start'] - pre).to_numpy()
    hi = (valid['hand_stop'] + STOP_GUARD).to_numpy()
    if cue_guard is not None:
        scored = (valid['hand_start'].notna() & (valid['rt'] >= MIN_RT)).to_numpy()
        lo     = lo.copy()
        lo[scored] = np.maximum(lo[scored], valid['led_on'].to_numpy()[scored] + cue_guard)
    m_lo, m_hi = [], []
    for a, b in zip(lo, hi):
        if m_lo and a <= m_hi[-1]:
            m_hi[-1] = max(m_hi[-1], b)
        else:
            m_lo.append(a)
            m_hi.append(b)
    m_lo, m_hi = np.array(m_lo), np.array(m_hi)
    hs   = use['hand_start'].to_numpy()
    w_lo = hs - pre if cue_guard is None else np.maximum(hs - pre,
                                                         use['led_on'].to_numpy() + cue_guard)
    return {'m_lo': m_lo, 'm_hi': m_hi, 'hs': hs, 'w_lo': w_lo, 'w_hi': hs + post,
            'free_min': (~_inside(t, m_lo, m_hi)).sum() * STEP / 60}


def score_events(trig, p):
    trig = np.asarray(trig, float)

    # First trigger inside each hit window.
    i    = np.searchsorted(trig, p['w_lo'], side='left')
    ok   = i < len(trig)
    hitv = np.zeros(len(p['hs']), bool)
    hitv[ok] = trig[i[ok]] <= p['w_hi'][ok]
    leads = p['hs'][hitv] - trig[i[hitv]]

    # Triggers in masks, hit windows and free time.
    in_mask = _inside(trig, p['m_lo'], p['m_hi'])
    in_hit  = _inside(trig, p['w_lo'], p['w_hi'])
    return {'n_trials': len(p['hs']), 'n_hit': int(hitv.sum()), 'leads': leads,
            'n_fp': int((~in_mask).sum()), 'n_motion': int((in_mask & ~in_hit).sum()),
            'free_min': p['free_min']}


def first_triggers(pid, run, fset, trig, ev, search=SEARCH):
    trig = np.asarray(trig, float)
    e    = ev[ev['hand_start'].notna() & (ev['rt'] >= MIN_RT)]
    led, hs, rt = e['led_on'].to_numpy(), e['hand_start'].to_numpy(), e['rt'].to_numpy()
    pre, post   = WINDOWS['B']

    # Pre-cue triggers and first trigger after LED.
    i_pre   = np.searchsorted(trig, led - PRE_CUE, side='left')
    pre_cue = (i_pre < len(trig)) & (trig[np.clip(i_pre, 0, max(len(trig) - 1, 0))] < led) \
              if len(trig) else np.zeros(len(led), bool)
    i_led   = np.searchsorted(trig, led, side='left')
    has     = (i_led < len(trig))
    first   = np.full(len(led), np.inf)
    first[has] = trig[i_led[has]] - led[has]
    cens    = first > search

    # First trigger inside window B.
    i_b   = np.searchsorted(trig, hs - pre, side='left')
    has_b = i_b < len(trig)
    hit_t = np.full(len(led), np.nan)
    hit_t[has_b] = trig[i_b[has_b]]
    hit_b = has_b & (hit_t <= hs + post)
    return [{'pid': pid, 'run': run, 'features': fset, 'rt': rt[k], 'pre_cue': bool(pre_cue[k]),
             'censored': bool(cens[k]), 'y': search if cens[k] else first[k],
             'hit_B': bool(hit_b[k]), 'hit_time_rel': hit_t[k] - led[k] if hit_b[k] else np.nan}
            for k in range(len(led))]


def tobit(x, y, cens, search=SEARCH):
    if len(x) < 5 or np.ptp(x) == 0:
        return np.nan, np.nan, np.nan
    obs = ~cens
    if obs.sum() >= 3:
        b0, a0 = np.polyfit(x[obs], y[obs], 1)
        s0 = max(np.std(y[obs] - (a0 + b0 * x[obs])), 1e-2)
    else:
        a0, b0, s0 = search, 0.0, 0.5

    def nll(p):
        a, b, ls = p
        s  = np.exp(ls)
        mu = a + b * x
        return -(norm.logpdf(y[obs], mu[obs], s).sum() + norm.logsf(search, mu[~obs], s).sum())

    res = minimize(nll, [a0, b0, np.log(s0)], method='L-BFGS-B')
    return res.x[0], res.x[1], np.exp(res.x[2])


def ols_slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return np.polyfit(x, y, 1)[0] if len(x) >= 5 and np.ptp(x) > 0 else np.nan


def logit_slope(x, z):
    x, z = np.asarray(x, float), np.asarray(z, float)
    if len(x) < 5 or np.ptp(x) == 0 or z.min() == z.max():
        return np.nan, np.nan
    X = np.column_stack([np.ones(len(x)), x])
    w = np.zeros(2)

    # Unpenalized Newton steps; no convergence means separation.
    for _ in range(LOGIT_ITER):
        p    = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        h    = (X * (p * (1 - p))[:, None]).T @ X
        step = np.linalg.lstsq(h, X.T @ (z - p), rcond=None)[0]
        w    = w + step
        if np.abs(step).max() < LOGIT_TOL:
            return w[0], w[1]
    return np.nan, np.nan


def two_part(x, y, cens):
    x, y, cens = np.asarray(x, float), np.asarray(y, float), np.asarray(cens, bool)
    trig = ~cens
    return {'p1_beta': logit_slope(x, trig.astype(float))[1],
            'p2_beta': ols_slope(x[trig], y[trig]), 'n_trig': int(trig.sum())}


def timer_delay(train, pre, post, cue_guard=0.0, grid=D_GRID):
    tr   = train[train['hand_start'].notna() & (train['rt'] >= MIN_RT)]
    lead = tr['rt'].to_numpy()[:, None] - grid
    hit  = (lead >= -post) & (lead <= pre) & (grid >= cue_guard)
    det  = hit.mean(axis=0)
    best = np.flatnonzero(det == det.max())
    mean_lead = np.where(hit, lead, 0).mean(axis=0)
    return grid[best[np.argmax(mean_lead[best])]]


def simulate(rng, kind, ev, t):
    bg = random_events(rng, TARGET_FP, t[0], t[-1])
    e  = ev[ev['hand_start'].notna()]
    if kind == 'cue-locked':
        true = e['led_on'].to_numpy() + SIM_CUE_LAG + rng.normal(0, SIM_JITTER, len(e))
    elif kind == 'movement-locked':
        true = e['hand_start'].to_numpy() - SIM_MOV_LAG + rng.normal(0, SIM_JITTER, len(e))
    else:
        true = np.array([])
    true = true[rng.random(len(true)) < SIM_DETECT]
    return refractory(np.sort(np.concatenate([bg, true])))


def simulate_failure(rng, kind, ev, t, fail, rate=None):
    if kind == 'random':
        return random_events(rng, rate, t[0], t[-1])
    bg = random_events(rng, TARGET_FP, t[0], t[-1])
    e  = ev[ev['hand_start'].notna()]
    rt = (e['rt_fail'] if 'rt_fail' in e else e['rt']).to_numpy()
    k  = np.clip(np.searchsorted(fail['edges'], rt, side='left') - 1, 0, len(fail['p_fail']) - 1)

    # Failed trials: missed, or for movement-locked streams also late after the hit window.
    failed = rng.random(len(e)) < fail['p_fail'][k]
    if kind == 'cue-locked':
        true = e['led_on'].to_numpy() + SIM_CUE_LAG + rng.normal(0, SIM_JITTER, len(e))
        keep = ~failed
    else:
        true = e['hand_start'].to_numpy() - SIM_MOV_LAG + rng.normal(0, SIM_JITTER, len(e))
        late = failed & (rng.random(len(e)) >= fail['p_miss'][k])
        true[late] = (e['hand_start'].to_numpy()[late] + WINDOWS['B'][1]
                      + rng.choice(fail['lags'], late.sum()))
        keep = ~failed | late
    return refractory(np.sort(np.concatenate([bg, true[keep]])))


def sign_flip_p(d):
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return np.nan
    obs   = abs(d.mean())
    signs = np.array(list(itertools.product((-1, 1), repeat=len(d))))
    return float(np.mean(np.abs((signs * d).mean(axis=1)) >= obs - 1e-12))


def choose_threshold(oof, data, train_runs, target_fp):
    allscores = np.concatenate(list(oof.values()))
    cands     = np.unique(np.quantile(allscores, THR_QUANTILES))[::-1]
    best, over = (-1.0, np.inf, cands[0]), 0
    for th in cands:
        n_hit = n_trial = n_fp = 0
        free  = 0.0
        for j in train_runs:
            r = score_events(detect_events(data[j]['t'], oof[j], th), data[j]['prep'])
            n_hit += r['n_hit']; n_trial += r['n_trials']; n_fp += r['n_fp']; free += r['free_min']
        fp, det = n_fp / free, n_hit / max(n_trial, 1)
        if fp <= target_fp and (det > best[0] or (det == best[0] and fp < best[1])):
            best = (det, fp, th)
        over = over + 1 if fp > STOP_FP * target_fp else 0
        if over >= STOP_RUN:
            break
    return best[2], best[1], best[0]


def fit_score(data, train_runs, score_run, cols, c):
    X = pd.concat([data[r]['X'][data[r]['label'] >= 0] for r in train_runs])
    y = np.concatenate([data[r]['label'][data[r]['label'] >= 0] for r in train_runs])
    model = make_model(c).fit(X[cols], y)
    return model.predict_proba(data[score_run]['X'][cols])[:, 1], int(model[-1].n_iter_[0])


def score_all(pid, run, detector, trig, preps, rep=0):
    rows = []
    for name, p in preps.items():
        r = score_events(trig, p)
        rows.append({'pid': pid, 'run': run, 'detector': detector, 'window': name, 'rep': rep,
                     'n_trials': r['n_trials'], 'n_hit': r['n_hit'], 'n_fp': r['n_fp'],
                     'n_motion': r['n_motion'], 'free_min': r['free_min'],
                     'leads': ';'.join(f'{x:.4f}' for x in r['leads'])})
    return rows


def _inside(x, lo, hi):
    if len(lo) == 0 or len(x) == 0:
        return np.zeros(len(x), bool)
    j = np.searchsorted(lo, x, side='right') - 1
    return (j >= 0) & (x < hi[np.clip(j, 0, None)])

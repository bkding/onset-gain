import itertools
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from onset_gain.gain_split import (check_units, layout, log_esp, logit_model, split_terms,
                                   split_units)
from onset_gain.runs import TEST
from onset_gain.slots import log_lik

# Synthetic strata, all cases from one generator.
SEED   = 0
N_ENUM = 500               # random cases against enumeration
N_ID   = 200               # random cases of the identity
SIZES  = (1, 2, 4, 10, 25) # trials per stratum, planted cases
RATE   = 0.04              # base rate per grid point
SPREAD = 0.8               # logit sd of the planted signal

# Limits.
TOL_ENUM = 1e-10 # nats
TOL_ID   = 1e-8  # nats
TOL_TIME = 1e-10 # bits per positive
TOL_ONE  = 1e-12 # share, one trial per stratum
TOL_CEIL = 0.1   # share, trial-level signal against 1 - 1/n


def main():
    res = synthetic()
    checks = [('recursion: log elementary symmetric polynomials match enumeration',
               check_enumeration),
              ('identity: when plus which is the log-likelihood', check_identity),
              ('time-only signal: which is zero', check_time_only),
              ('trial-level signal: which share near 1 - 1/n, zero with one trial',
               check_trial_level),
              ('units: held-out runs only with --holdout, and only those', check_held_units),
              ('logit model: M1 from given logits, M0 kept, when plus which its log-likelihood',
               check_logit_model)]
    bad = 0
    for name, check in checks:
        try:
            check(res)
            print(f'PASS  {name}')
        except AssertionError as e:
            bad += 1
            print(f'FAIL  {name}: {e}')
    print(res[2].to_string(index=False))
    print(f'{len(checks) - bad}/{len(checks)} passed')
    return int(bad > 0)


def test_gain_split():
    assert main() == 0


def synthetic(seed=SEED):
    # Worst gaps of the recursion and of the identity, and the planted cases.
    rng, worst_e, worst_i = np.random.default_rng(seed), 0.0, 0.0
    for _ in range(N_ENUM):
        n   = int(rng.integers(1, 9))
        k   = int(rng.integers(0, n + 1))
        eta = rng.normal(0, 2, n)
        ref = [np.logaddexp.reduce([eta[list(c)].sum()
                                    for c in itertools.combinations(range(n), j)])
               for j in range(k + 1)]
        worst_e = max(worst_e, float(np.max(np.abs(log_esp(eta, k) - ref))))
    for _ in range(N_ID):
        m   = int(rng.integers(5, 200))
        sid = rng.integers(0, max(1, m // 4), m)
        d   = rng.normal(-2, 1.5, m)
        y   = (rng.random(m) < 1 / (1 + np.exp(-d))).astype(int)
        l1, l0 = -np.logaddexp(0, -d), -np.logaddexp(0, d)
        when, which = split_terms(y, d, l0, layout(sid))
        worst_i = max(worst_i, abs(when + which - log_lik(y, l1, l0)))

    # Planted cases: n trials wait per stratum at the base rate; the time-only model is flat.
    b = np.log(RATE / (1 - RATE))
    g = rng.normal(0, 1, 200000)
    lo, hi = b - 3, b + 1
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if (1 / (1 + np.exp(-(mid + SPREAD * g)))).mean() > RATE else (mid, hi)
    rows = []
    for n in SIZES:
        n_strata = max(6000, 60000 // n)
        lay = layout(np.repeat(np.arange(n_strata), n))
        d0  = np.full(n_strata * n, b)
        for case in ('trial', 'time'):
            if case == 'trial':
                d1 = mid + SPREAD * rng.normal(0, 1, n_strata * n)
            else:
                d1 = np.repeat(b + SPREAD * rng.normal(0, 1, n_strata), n)
            y = (rng.random(n_strata * n) < 1 / (1 + np.exp(-d1))).astype(int)
            w0, q0 = split_terms(y, d0, -np.logaddexp(0, d0), lay)
            w1, q1 = split_terms(y, d1, -np.logaddexp(0, d1), lay)
            rows.append({'case': case, 'n': n, 'share': (q1 - q0) / ((w1 + q1) - (w0 + q0)),
                         'which_bits': (q1 - q0) / (y.sum() * np.log(2)), 'ceiling': 1 - 1 / n})
    return worst_e, worst_i, pd.DataFrame(rows)


def check_enumeration(res):
    assert res[0] <= TOL_ENUM, f'differs by {res[0]:.2e}'


def check_identity(res):
    assert res[1] <= TOL_ID, f'differs by {res[1]:.2e}'


def check_time_only(res):
    t = res[2][res[2]['case'] == 'time']
    worst = t['which_bits'].abs().max()
    assert worst <= TOL_TIME, f'which up to {worst:.2e}'


def check_trial_level(res):
    t = res[2][res[2]['case'] == 'trial']
    assert abs(t.loc[t['n'] == 1, 'share'].iloc[0]) <= TOL_ONE, 'which with one trial per stratum'
    gap = (t['share'] - t['ceiling']).abs().max()
    assert gap <= TOL_CEIL, f'share {gap:.3f} from 1 - 1/n'


def check_held_units(_):
    arr = {f't|{r}': np.zeros(3) for r in (1, 2, 3)}
    assert split_units(arr, None, 1) == [1, 2, 3], 'dev pass: not every run in turn'
    arr['holdout|3'] = np.array(True)
    with tempfile.TemporaryDirectory() as tmp:
        same, other = Path(tmp) / 'same.csv', Path(tmp) / 'other.csv'
        pd.DataFrame({'participant': [1, 2], 'run': [3, 1]}).to_csv(same, index=False)
        pd.DataFrame({'participant': [1], 'run': [2]}).to_csv(other, index=False)
        assert split_units(arr, str(same), 1) == [3], 'held-out pass: not the held-out unit alone'
        _refused('dev pass on held-out scores', split_units, arr, None, 1)
        _refused('other held-out runs', split_units, arr, str(other), 1)
    _refused('--holdout without held-out runs', split_units, {'t|1': np.zeros(3)}, TEST, 1)
    check_units(1, [3], [1, 2], [3])
    check_units(1, [2], [1, 2], [])
    _refused('a dev run at unblinding', check_units, 1, [2], [1, 2], [3])
    _refused('a run without events', check_units, 1, [3], [1, 2], [])


def check_logit_model(_):
    rng = np.random.default_rng(SEED + 1)
    m   = 300
    d0, d1 = rng.normal(-3, 1, m), rng.normal(-3, 1.5, m)
    y   = (rng.random(m) < 1 / (1 + np.exp(-d1))).astype(int)
    fit = lambda d: (-np.logaddexp(0, -d), -np.logaddexp(0, d), d)
    f   = {'y': y, 'm0': fit(d0), 'm1': fit(d0 + 1), 'll1': 0.0}
    g   = logit_model(f, d1)
    assert g['m0'] is f['m0'] and f['ll1'] == 0.0, 'M0 or the refit changed'
    assert np.array_equal(g['m1'][2], d1), 'M1 logits not the given ones'
    assert g['ll1'] == log_lik(y, *fit(d1)[:2]), 'M1 log-likelihood not from the given logits'
    when, which = split_terms(y, g['m1'][2], g['m1'][1], layout(rng.integers(0, 40, m)))
    assert abs(when + which - g['ll1']) <= TOL_ID, 'when plus which not the log-likelihood'
    assert logit_model(f, None) is None, 'a fold without logits kept'
    _refused('logits of another length', logit_model, f, d1[:-1])


def _refused(case, f, *args):
    try:
        f(*args)
    except ValueError:
        return
    raise AssertionError(f'{case} accepted')


if __name__ == '__main__':
    sys.exit(main())

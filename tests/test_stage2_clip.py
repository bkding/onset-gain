import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.linear_model import LogisticRegression

# Main-text scripts on the import path.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts' / 'main'))

import detection_curves  # noqa: E402
from onset_gain import gain  # noqa: E402
from onset_gain.slots import clip_counts, stage2_clip, stage2_fit, stage2_logp  # noqa: E402

# Synthetic data.
SEED  = 0
N_RUN = 400        # grid points per run
N_OUT = 20         # leading points outside the risk set
RUNS  = (1, 2, 3)
KEY   = '+0.00'
C2    = 1.0
BOUND = 3.0        # first-stage scores inside the risk set lie in [-BOUND, BOUND]
WIDE  = 3.0        # the wide run spreads this much more
FAR   = 50.0       # value outside the risk set, never fitted


def main():
    checks = [('off: identical to the functions without clipping', check_off_identical),
              ('on: fit unchanged, in-range values kept, out-of-range values at the bound',
               check_on_values),
              ('Time never clipped', check_time_never_clipped),
              ('bounds only from the fitted rows', check_bounds_from_fit_rows),
              ('gain rows: folds without clipping equal off, Time|- always equal', check_gain_rows),
              ('detection: held and training-run scores clipped, others equal', check_detection)]
    bad = 0
    for name, check in checks:
        try:
            check()
            print(f'PASS  {name}')
        except AssertionError as e:
            bad += 1
            print(f'FAIL  {name}: {e}')
    print(f'{len(checks) - bad}/{len(checks)} passed')
    return int(bad > 0)


def test_stage2_clip():
    assert main() == 0


def check_off_identical():
    rng = np.random.default_rng(SEED)
    for dtype in (np.float64, np.float32):
        Z, y = _train(rng, 3)
        Zh   = (WIDE * BOUND * rng.standard_normal((N_RUN, 3))).astype(dtype)
        old  = _old_fit(Z, y, C2)
        for clip in (None, [False, False, False]):
            new = stage2_fit(Z, y, C2) if clip is None else stage2_fit(Z, y, C2, clip)
            assert len(new) == 3, 'off fit carries clipping state'
            _assert_same_fit(new, old)
            for a, b in zip(stage2_logp(new, Zh), _old_logp(old, Zh)):
                assert np.array_equal(a, b), f'off logp differs ({dtype.__name__})'


def check_on_values():
    rng = np.random.default_rng(SEED + 1)
    Z, y = _train(rng, 2)
    off  = stage2_fit(Z, y, C2)
    fit  = stage2_fit(Z, y, C2, [False, True])
    _assert_same_fit(fit, off)
    cols, lo, hi = fit[3]
    assert list(cols) == [1], 'wrong clipped columns'
    assert lo[0] == Z[:, 1].min() and hi[0] == Z[:, 1].max(), 'bounds are not the fitted range'
    Zh   = (WIDE * BOUND * rng.standard_normal((N_RUN, 2))).astype(np.float32)
    keep = Zh.copy()
    Zc   = stage2_clip(fit, Zh)
    assert np.array_equal(Zh, keep), 'input modified in place'
    low, high = Zh[:, 1] < lo[0], Zh[:, 1] > hi[0]
    inside = ~low & ~high
    assert low.any() and high.any() and inside.any(), 'test data do not cover all cases'
    assert np.array_equal(Zc[inside, 1], Zh[inside, 1]), 'in-range value changed'
    assert np.all(Zc[low, 1] == lo[0]) and np.all(Zc[high, 1] == hi[0]), 'not clipped to bound'
    assert np.array_equal(Zc[:, 0], Zh[:, 0]), 'unflagged column changed'
    for a, b in zip(stage2_logp(fit, Zh), stage2_logp(off, Zc)):
        assert np.array_equal(a, b), 'on logp is not the model on clipped inputs'
    s_on, s_off = stage2_logp(fit, Zh)[2], stage2_logp(off, Zh)[2]
    assert np.array_equal(s_on[inside], s_off[inside]), 'unclipped rows differ'
    assert not np.any(s_on[~inside] == s_off[~inside]), 'clipped rows unchanged'
    (j, n, n_lo, n_hi, a, b), = clip_counts(fit, Zh)
    assert (j, n, n_lo, n_hi) == (1, N_RUN, int(low.sum()), int(high.sum())), 'wrong counts'
    assert (a, b) == (lo[0], hi[0]), 'wrong bounds in counts'


def check_time_never_clipped():
    rng   = np.random.default_rng(SEED + 2)
    Z, y  = _train(rng, 2)
    flags = [m != 'Time' for m in ('Time', 'EEG')]
    fit   = stage2_fit(Z, y, C2, flags)
    assert list(fit[3][0]) == [1], 'Time column flagged'
    Zh = Z[:50].copy()
    Zh[:, 0] = 100 * BOUND
    for a, b in zip(stage2_logp(fit, Zh), stage2_logp(stage2_fit(Z, y, C2), Zh)):
        assert np.array_equal(a, b), 'out-of-range Time value clipped'
    assert len(stage2_fit(Z[:, :1], y, C2, flags[:1])) == 3, 'Time-only model carries clipping'


def check_bounds_from_fit_rows():
    rng = np.random.default_rng(SEED + 3)
    arr = _arr(rng, wide=None)
    for mode in ('loose', 'strict'):
        for held in RUNS:
            Z_tr, y_tr = gain.stage2_train(arr, RUNS, held, KEY, ('Time', 'EEG'), mode)
            fit  = stage2_fit(Z_tr, y_tr, C2, [False, True])
            vals = np.concatenate([_fitted_eeg(arr, held, r, mode) for r in RUNS if r != held])
            assert fit[3][1][0] == vals.min() and fit[3][2][0] == vals.max(), \
                f'bounds not from fitted rows ({mode}, held {held})'
            assert -FAR < fit[3][1][0] and fit[3][2][0] < FAR, \
                f'non-fitted value entered the bounds ({mode})'


def check_gain_rows():
    rng = np.random.default_rng(SEED + 4)
    for wide in (None, 3):
        arr = _arr(rng, wide)
        for name in ('Time|-', 'EEG|Time'):
            base, added = gain.COMPARISONS[name]
            for mode in ('loose', 'strict'):
                off  = gain.gain_rows(arr, list(RUNS), KEY, name, base, added, mode, 1, None, C2)
                clip = []
                on   = gain.gain_rows(arr, list(RUNS), KEY, name, base, added, mode, 1, None,
                                      C2, clip)
                assert len(on) == len(off) == len(RUNS), 'fold rows missing'
                if name == 'Time|-':
                    assert not clip, 'Time|- produced clipping rows'
                    assert all(_same_row(a, b) for a, b in zip(on, off)), 'Time|- differs'
                    continue
                n_cut = {c[4]: c[8] + c[9] for c in clip if c[5] == 'M1'}
                assert set(n_cut) == set(RUNS), 'clipping counts missing'
                for a, b in zip(on, off):
                    same = _same_row(a, b)
                    assert same == (n_cut[a['held']] == 0), \
                        f'held {a["held"]}: {n_cut[a["held"]]} clipped, rows same = {same}'
                if wide is None:
                    assert sum(n_cut.values()) == 0, 'clipping without a wide run'
                else:
                    assert n_cut[wide] > 0, 'wide held run not clipped'


def check_detection():
    rng = np.random.default_rng(SEED + 5)
    arr = _arr(rng, wide=3)
    arr[f'EEG|{KEY}|2'][N_OUT + 5] = np.nan
    with tempfile.TemporaryDirectory() as tmp:
        np.savez_compressed(Path(tmp) / 'oos_1.npz', **arr)
        out = {flag: detection_curves.slot_scores(_det_args(tmp, flag), 1, KEY)
               for flag in (False, True)}
    assert 'clip' not in out[False] and out[True]['clip'], 'clipping rows wrong'
    for det in ('Time', 'EEG'):
        for held in RUNS:
            a, b = out[False]['det'][det][held], out[True]['det'][det][held]
            assert np.array_equal(a[0], b[0], equal_nan=True) and \
                all(np.array_equal(a[1][r], b[1][r], equal_nan=True) for r in a[1]), \
                f'{det} detector changed'
    rows = out[True]['clip']
    for held in RUNS:
        (s_off, tr_off), (s_on, tr_on) = (out[f]['det']['Time+EEG'][held] for f in (False, True))
        Z_tr, y_tr = gain.stage2_train(arr, RUNS, held, KEY, ('Time', 'EEG'), 'loose')
        lo, hi = Z_tr[:, 1].min(), Z_tr[:, 1].max()
        for role, run, s0, s1 in [('held', held, s_off, s_on)] + [('train', r, tr_off[r], tr_on[r])
                                                                 for r in tr_off]:
            eeg  = arr[f'EEG|{KEY}|{run}'].astype(float)
            ok   = np.isfinite(eeg)
            cut  = ok & ((eeg < lo) | (eeg > hi))
            assert np.array_equal(s0[~cut], s1[~cut]), f'{role} run {run}: unclipped points differ'
            assert not np.any(s0[cut] == s1[cut]), f'{role} run {run}: clipped points unchanged'
            assert np.all(s1[~ok] == detection_curves.NO_SCORE), 'missing score triggers'
            row, = [r for r in rows if r[1:5] == ('Time+EEG', held, role, run)]
            assert row[6] == ok.sum() and row[7] + row[8] == cut.sum(), f'{role} run {run}: counts'
            if role == 'train':
                assert np.all(cut[:N_OUT]), 'non-fitted training points not clipped'


def _train(rng, k):
    y = (rng.random(N_RUN) < 0.2).astype(int)
    Z = rng.standard_normal((N_RUN, k)) + y[:, None]
    return Z, y


def _arr(rng, wide):
    arr = {}
    for r in RUNS:
        t = np.round(np.arange(N_RUN) * 0.05, 2)
        y = (rng.random(N_RUN) < 0.15).astype(np.int8)
        y[:N_OUT] = -1
        time = (rng.standard_normal(N_RUN) + 2 * y).astype(np.float32)
        eeg  = np.clip(rng.standard_normal(N_RUN) + y, -BOUND, BOUND)
        eeg[N_OUT:N_OUT + 2] = (-BOUND, BOUND)
        if r == wide:
            eeg = eeg * WIDE
        eeg[:N_OUT] = FAR
        arr.update({f't|{r}': t, f'lab|{KEY}|{r}': y, f'Time|{KEY}|{r}': time,
                    f'EEG|{KEY}|{r}': eeg.astype(np.float32)})
    for held in RUNS:
        for r in RUNS:
            if r == held:
                continue
            gap = np.zeros(N_RUN, bool)
            gap[N_OUT + 100:N_OUT + 110] = True
            blk = arr[f'EEG|{KEY}|{r}'].copy()
            blk[gap] = -FAR
            arr[f'blk|Time|{KEY}|{held}|{r}'] = arr[f'Time|{KEY}|{r}'].copy()
            arr[f'blk|EEG|{KEY}|{held}|{r}'] = blk
            arr[f'gap|{held}|{r}'] = gap
    return arr


def _fitted_eeg(arr, held, r, mode):
    y    = arr[f'lab|{KEY}|{r}']
    keep = y >= 0
    if mode == 'strict':
        keep &= ~arr[f'gap|{held}|{r}']
        return arr[f'blk|EEG|{KEY}|{held}|{r}'][keep].astype(float)
    return arr[f'EEG|{KEY}|{r}'][keep].astype(float)


def _det_args(scores, flag):
    return SimpleNamespace(scores=scores, scores_extra=None, extra=None, extra_alone=False,
                           main_mode='loose', dataset='thapa', stage2_c=C2, score_clip=flag)


def _same_row(a, b):
    return a.keys() == b.keys() and all(
        a[k] == b[k] or (isinstance(a[k], float) and np.isnan(a[k]) and np.isnan(b[k])) for k in a)


def _assert_same_fit(a, b):
    assert np.array_equal(a[0].coef_, b[0].coef_), 'coefficients differ'
    assert np.array_equal(a[0].intercept_, b[0].intercept_), 'intercepts differ'
    assert np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2]), 'standardization differs'


# Second stage without clipping, verbatim, as the reference for the off path.

def _old_fit(Z, y, c):
    mu, sd = Z.mean(axis=0), np.clip(Z.std(axis=0), 1e-12, None)
    m = LogisticRegression(C=c, max_iter=5000, tol=1e-10)
    m.fit((Z - mu) / sd, y)
    return m, mu, sd


def _old_logp(fit, Z):
    m, mu, sd = fit
    d = m.decision_function((Z - mu) / sd)
    return -np.logaddexp(0, -d), -np.logaddexp(0, d), d


if __name__ == '__main__':
    sys.exit(main())

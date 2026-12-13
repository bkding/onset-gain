import sys
from pathlib import Path

import numpy as np

# Main-text scripts on the import path.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts' / 'main'))

import conditional_gain  # noqa: E402
from onset_gain.conditional import conditional_fit, conditional_select  # noqa: E402
from onset_gain.config import N_BLOCKS  # noqa: E402
from onset_gain.slots import stage2_fit, stage2_logp  # noqa: E402

# Synthetic data: paths reached only with held-out runs, which the development folds never take.
SEED   = 0
N_RUN  = 480       # grid points per run
N_FEAT = 41        # signal features
STEP   = 0.05      # s, grid
KEY    = '+0.00'
HELD   = 99        # held-out unit
TOL    = 1e-10     # logit, conditional model at c = 1 against the two-stage model


def main():
    checks = [('conditional: held-out labels change neither the choice nor the fit',
               check_conditional_labels),
              ('conditional: two training sets, both in the inner groups and the final fit',
               check_conditional_two_sets),
              ('conditional: one feature at c = 1 is the clipped two-stage model',
               check_conditional_two_stage)]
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


def test_holdout_paths():
    assert main() == 0


def check_conditional_labels():
    rng = np.random.default_rng(SEED)
    arr, feats = _arr(rng, (1, 2))
    a = _select(arr, feats, [1, 2])
    arr[f'lab|{KEY}|{HELD}'] = 1 - arr[f'lab|{KEY}|{HELD}']
    b = _select(arr, feats, [1, 2])
    assert a[1] == b[1] and np.array_equal(a[2], b[2]), 'choice or fit changed'
    assert np.array_equal(a[0], b[0]), 'held-out logit changed'


def check_conditional_two_sets():
    rng = np.random.default_rng(SEED + 1)
    arr, feats = _arr(rng, (1, 2))
    X, y, group, V, _ = conditional_gain._rows(arr, feats, 'EEG', HELD, [1, 2], KEY)
    assert set(group) == {1, 2} and len(y) == 2 * N_RUN, 'not both sets'
    for r in (1, 2):
        assert np.array_equal(X[group == r, 1:], feats[r]), f'set {r}: features differ'
    assert np.array_equal(V[:, 1:], feats[HELD]), 'held-out features differ'
    arr, feats = _arr(rng, (1,))
    _, _, group, _, _ = conditional_gain._rows(arr, feats, 'EEG', HELD, [1], KEY)
    assert set(group) == set(range(N_BLOCKS)), 'single set: not four blocks'


def check_conditional_two_stage():
    rng = np.random.default_rng(SEED + 2)
    y = (rng.random(N_RUN) < 0.2).astype(int)
    X = rng.standard_normal((N_RUN, 2)) + y[:, None]
    V = 3 * rng.standard_normal((N_RUN, 2))
    d, info = conditional_fit(X, y, V, 1.0)
    ref = stage2_logp(stage2_fit(X, y, 1.0, [False, True]), V)[2]
    assert info['n_low'] > 0 and info['n_high'] > 0, 'test data not clipped on both sides'
    assert np.abs(d - ref).max() <= TOL, f'differs by {np.abs(d - ref).max():.2e}'


def _arr(rng, train):
    # Labels, strict timing and signal scores on the training sets, the outer timing logit.
    arr, feats = {}, {}
    for r in (*train, HELD):
        arr[f't|{r}'] = np.arange(N_RUN) * STEP
        arr[f'lab|{KEY}|{r}'] = rng.integers(0, 2, N_RUN).astype(np.int8)
        feats[r] = rng.standard_normal((N_RUN, N_FEAT))
    for r in train:
        arr[f'blk|Time|{KEY}|{HELD}|{r}'] = rng.standard_normal(N_RUN).astype(np.float32)
        arr[f'blk|EEG|{KEY}|{HELD}|{r}'] = rng.standard_normal(N_RUN).astype(np.float32)
    arr[f'Time|{KEY}|{HELD}'] = rng.standard_normal(N_RUN).astype(np.float32)
    return arr, feats


def _select(arr, feats, train):
    X, y, group, V, _ = conditional_gain._rows(arr, feats, 'EEG', HELD, train, KEY)
    d, info, loss = conditional_select(X, y, group, V)
    return d, info, loss


if __name__ == '__main__':
    sys.exit(main())

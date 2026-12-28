import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

# Main-text scripts on the import path.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts' / 'main'))

import conditional_gain  # noqa: E402
import detection_curves  # noqa: E402
import information_gain  # noqa: E402
import tables  # noqa: E402
from onset_gain.conditional import conditional_fit, conditional_select  # noqa: E402
from onset_gain.config import N_BLOCKS  # noqa: E402
from onset_gain.decoders import INNER_GROUPS, _inner_groups  # noqa: E402
from onset_gain.online import choose_threshold, detect_events  # noqa: E402
from onset_gain.slots import PRE_KEYS, stage2_fit, stage2_logp  # noqa: E402

# Synthetic data: paths reached only with held-out runs, which the development folds never take.
SEED   = 0
N_RUN  = 480       # grid points per run
N_FEAT = 41        # signal features
STEP   = 0.05      # s, grid
KEY    = '+0.00'
HELD   = 99        # held-out unit
TOL    = 1e-10     # logit, conditional model at c = 1 against the two-stage model


def main():
    checks = [('EEGNet: two training units in turn, other groupings unchanged', check_eegnet_groups),
              ('conditional: held-out labels change neither the choice nor the fit',
               check_conditional_labels),
              ('conditional: two training sets, both in the inner groups and the final fit',
               check_conditional_two_sets),
              ('conditional: one feature at c = 1 is the clipped two-stage model',
               check_conditional_two_stage),
              ('threshold: never trigger only without a threshold within budget',
               check_threshold_fallback),
              ('actual rate: never-trigger point, kept zero point, missing curve', check_origin),
              ('trial counts: held-out units only, gains and dev counts unchanged',
               check_held_trials),
              ('held-out tables: no development output, the injection among them',
               check_held_tables),
              ('gains: a non-finite fold stops the second stage, EEGNet and conditional tables',
               check_finite_gains)]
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


def check_eegnet_groups():
    units = {r: {'t': np.arange(N_RUN) * STEP} for r in (1, 2, 3, HELD)}
    y     = {r: np.zeros(N_RUN, np.int8) for r in units}
    for time_blocks in (False, True):
        for train in ([1, 2], [2, 1]):
            groups, extra = _inner_groups(y, units, train, time_blocks)
            assert len(groups) == 2 and not extra, 'two units: not two whole-unit folds'
            assert [(list(s), list(f)) for s, f in groups] == [([2], [1]), ([1], [2])], \
                'two units: not fitted in turn, earlier first'
            assert all(v.all() for g in groups for part in g for v in part.values()), \
                'two units: part of a unit left out'
    groups, extra = _inner_groups(y, units, [1], True)
    assert len(groups) == N_BLOCKS and list(extra) == ['gap|{held}|1'], 'single set: not blocks'
    groups, _ = _inner_groups(y, units, [1, 2, 3], False)
    assert [list(s) for s, _ in groups] == [[1], [2], [3]], 'three runs: not run groups'
    groups, extra = _inner_groups(y, units, [1], False)
    assert len(groups) == INNER_GROUPS and extra, 'single run: not three blocks'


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


def check_threshold_fallback():
    t     = np.arange(100) * STEP
    score = {1: np.arange(100.0)}
    prep  = {'m_lo': np.array([1.0]), 'm_hi': np.array([2.0]), 'hs': np.array([1.5]),
             'w_lo': np.array([1.0]), 'w_hi': np.array([1.5]), 'free_min': 0.1}
    data  = {1: {'t': t, 'prep': prep}}
    assert choose_threshold(score, data, [1], 0.25) == (np.inf, 0.0, 0.0), 'no fallback'
    assert not len(detect_events(t, score[1] + 1e6, np.inf)), 'never-trigger point triggered'
    data[1]['prep'] = {**prep, 'm_hi': np.array([6.0])}
    th, fp, det = choose_threshold(score, data, [1], 0.25)
    assert np.isfinite(th) and fp == det == 0, 'zero point within budget not kept'
    empty = {k: np.array([]) for k in ('hs', 'w_lo', 'w_hi')}
    for oof, update in [({}, {}), (score, {'free_min': 0}), (score, empty)]:
        try:
            choose_threshold(oof, {1: {'t': t, 'prep': {**prep, **update}}}, [1], 0.25)
        except ValueError:
            continue
        raise AssertionError('undefined training rates accepted')


def check_origin():
    # Points (nominal budget, actual rate, detection %) per participant; 4 has no false-alarm time.
    curves = {1: [(1, 2.0, 30), (2, 3.0, 40)], 2: [(1, 0.5, 0), (2, 3.0, 10)],
              3: [(1, 0.0, 0), (2, 3.0, 5)], 4: [(1, 0.5, 20), (2, 3.0, 40)]}
    rows = []
    for pid, pts in curves.items():
        for fp, rate, det in pts:
            rows.append({'pid': pid, 'detector': 'EEG', 'fp_target': fp, 'window': 'end+0.00',
                         'n_trials': 10, 'n_hit': det / 10, 'n_fp': rate,
                         'free_min': np.nan if pid == 4 else 1.0, 'detect_pct': det,
                         'fp_per_min': rate, 'lead_med_ms': 100.0})
            rows.append({'pid': pid, 'detector': 'Random (EEG)', 'fp_target': fp,
                         'window': 'end+0.00', 'detect_pct': 1.0, 'fp_per_min': rate})
    with tempfile.TemporaryDirectory() as tmp:
        pd.DataFrame(rows).to_csv(Path(tmp) / 'operating_points.csv', index=False)
        detection_curves.summarize_actual(SimpleNamespace(from_dir=None), Path(tmp))
        out = pd.read_csv(Path(tmp) / 'operating_points_actual.csv')
    at = out[out['rate'] == 1.0].set_index('pid')
    assert at.loc[1, 'origin'] and at.loc[1, 'detect_pct'] == 0, 'none within r: no origin'
    assert at.loc[1, 'random_pct'] == 0 and np.isnan(at.loc[1, 'lead_med_ms']), 'origin values'
    assert at.loc[2, 'origin'] and at.loc[2, 'fp_per_min'] == 0, 'zero detection with alarms kept'
    assert not at.loc[3, 'origin'] and at.loc[3, 'fp_target'] == 1, 'zero point replaced'
    assert not at.loc[4, 'origin'] and np.isnan(at.loc[4, 'detect_pct']), 'undefined curve filled'
    assert not out.loc[(out['pid'] == 1) & (out['rate'] == 2.0), 'origin'].iloc[0], \
        'point within r replaced'


def check_held_trials():
    # Two dev runs and one held-out run per participant, the held-out run marked in the score file
    # or not, as on dev outputs.
    out = {}
    for marked in (False, True):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for pid in (1, 2):
                pd.DataFrame([{'pid': pid, 'key': KEY, 'run': r, 'n_trials': 10 * r, 'n_pos': 2,
                               'n_neg': 50} for r in (1, 2, HELD)]).to_csv(
                    d / f'labels_{pid}.csv', index=False)
                pd.DataFrame([{'pid': pid, 'key': KEY, 'comparison': 'EEG|Time', 'mode': 'strict',
                               'held': HELD, 'll0': -50.0, 'll1': -49.0 + pid,
                               'n_trials': 10 * HELD, 'auc0': .6, 'auc1': .7, 'coef_added': 1.0,
                               'auc_signal': .65}]).to_csv(d / f'gain_{pid}.csv', index=False)
                mark = {f'holdout|{HELD}': np.array(True)} if marked else {}
                np.savez(d / f'oos_{pid}.npz', **{f't|{HELD}': np.zeros(1)}, **mark)
            information_gain.summarize(SimpleNamespace(score_clip=False, main_mode='strict'),
                                       [1, 2], d)
            out[marked] = (pd.read_csv(d / 'n_trials.csv', index_col=0),
                           pd.read_csv(d / 'group_gain.csv'))
    assert (out[True][0][KEY] == 10 * HELD).all(), 'held-out count includes the training units'
    assert (out[False][0][KEY] == 10 * (1 + 2 + HELD)).all(), 'dev count changed'
    pd.testing.assert_frame_equal(out[True][1], out[False][1])


def check_held_tables():
    # The extra gain of the injected potential is +0.20 on dev runs; the held-out gain without it
    # is 0.30. A held-out table must not subtract one from the other.
    with tempfile.TemporaryDirectory() as tmp:
        dev, held = Path(tmp), Path(tmp) / 'held_x'
        _gain_dir(dev / 'thapa/information_gain', 0.0)
        _gain_dir(held / 'thapa/information_gain', 0.3)
        for a in tables.AMPS:
            _gain_dir(dev / f'thapa/injection/A{a}', 0.2)
        steps = {'main.thapa.information_gain': held / 'thapa/information_gain',
                 'main.thapa.injection': dev / 'thapa/injection',
                 'main.thapa.window_auc': dev / 'thapa/window_auc',
                 'main.thapa.eegnet': held / 'thapa/eegnet',
                 'main.thapa.detection_curves': held / 'thapa/detection_curves'}
        (held / 'steps_on.txt').write_text(''.join(f'{s} {d}\n' for s, d in steps.items()))
        out = {}
        for flag in ([], ['--held']):
            o = held / f'tables{len(flag)}'
            sys.argv = ['tables.py', str(held / 'steps_on.txt'), *flag, '--out', str(o)]
            tables.main()
            out[bool(flag)] = o
        inj = pd.read_csv(out[False] / 'injection.csv')
        assert np.allclose(inj['extra'], -0.1), 'mixed tables not reproduced'
        assert not (out[True] / 'injection.csv').exists(), 'held-out injection table written'
        pd.testing.assert_frame_equal(pd.read_csv(out[True] / 'gain.csv'),
                                      pd.read_csv(out[False] / 'gain.csv'))


def check_finite_gains():
    # Two participants, one held-out fold per slot; then one log-likelihood NaN, which the sums
    # would skip, or -inf, which the group statistics would drop.
    for value in (None, np.nan, -np.inf):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            gain, net, cond = (d / x for x in ('information_gain', 'eegnet', 'conditional_gain'))
            for x in (gain, net, cond):
                x.mkdir()
            rows = [{'pid': p, 'key': k, 'held': HELD, 'comparison': 'EEG|Time', 'mode': 'strict',
                     'll0': -50.0, 'll1': -49.0 + p, 'n_trials': 10, 'n_pos': 20, 'n_neg': 300,
                     'auc0': .6, 'auc1': .7, 'coef_added': 1.0, 'auc_signal': .65}
                    for p in (1, 2) for k in PRE_KEYS]
            for p in (1, 2):
                g = pd.DataFrame([r for r in rows if r['pid'] == p])
                n = g[g['key'].isin(('-0.50', '+0.00'))].assign(comparison='EEGNet|Time')
                c = g.assign(signal='EEG', ll=-48.0, c=1.0, n_low=0, n_high=0, iterations=5,
                             converged=True)
                if value is not None and p == 2:
                    for t, col in ((g, 'll1'), (n, 'll1'), (c, 'll')):
                        t.loc[t.index[0], col] = value
                g.to_csv(gain / f'gain_{p}.csv', index=False)
                n.to_csv(net / f'gain_{p}.csv', index=False)
                c.to_csv(cond / f'conditional_{p}.csv', index=False)
            stops = {'second stage': _stops(information_gain.summarize, SimpleNamespace(
                score_clip=False, main_mode='strict'), [1, 2], gain)}
            g = pd.DataFrame(rows)
            g.to_csv(gain / 'gain_folds.csv', index=False)
            g.assign(dI=0.1).to_csv(gain / 'subject_gain.csv', index=False)
            dirs = {'main.thapa.information_gain': gain, 'main.thapa.eegnet': net,
                    'main.thapa.conditional_gain': cond}
            stops['EEGNet'] = _stops(tables.eegnet_rows, dirs, 'thapa')
            stops['conditional'] = _stops(tables.conditional, dirs, 'thapa')
            assert all(v == (value is not None) for v in stops.values()), f'{value}: {stops}'


def _stops(f, *args):
    try:
        f(*args)
    except SystemExit:
        return True
    return False


def _gain_dir(d, dI):
    # Second-stage tables of three participants with the same EEG gain in every slot.
    d.mkdir(parents=True)
    s = pd.DataFrame([{'pid': p, 'key': k, 'comparison': 'EEG|Time', 'mode': 'strict',
                       'n_trials': 20, 'dI': dI, 'auc1': .7, 'auc_signal': .6}
                      for p in (1, 2, 3) for k in PRE_KEYS])
    s.to_csv(d / 'subject_gain.csv', index=False)
    s.to_csv(d / 'gain_folds.csv', index=False)
    pd.DataFrame([{'comparison': 'EEG|Time', 'mode': 'strict', 'key': k, 'n': 3, 'dI_mean': dI,
                   'ci_low': dI, 'ci_high': dI, 'n_pos': 3 * (dI > 0), 'p': .25, 'p_holm': 1.0,
                   'auc_signal': .6} for k in PRE_KEYS]).to_csv(d / 'group_gain.csv', index=False)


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

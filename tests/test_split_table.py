import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

# Main-text scripts on the import path.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts' / 'main'))

import tables  # noqa: E402
from onset_gain.online import flip_p  # noqa: E402
from onset_gain.slots import PRE_KEYS, boot_ci, by_pid  # noqa: E402

# Synthetic participant splits: 23 numeric participants (Monte Carlo sign-flip), main binning.
SEED   = 0
N_PIDS = 23
KEYS   = ('-0.50', '+0.00')


def main():
    checks = [('pairs: all present, every participant used', check_complete),
              ('pairs: lead missing under one onset definition is a normal missing pair',
               check_onset_missing),
              ('pairs: lead missing for one estimator on the same rows fails that lead',
               check_same_rows_missing),
              ('pairs: non-finite values and different rows fail the lead', check_failures),
              ('kinematic onsets: named without common trials', check_names),
              ('participant order: numeric IDs as numbers, as in the gain tables', check_order),
              ('onset trials: totals, and same trials only without kinematic-only trials',
               check_onset_trials)]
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


def test_split_table():
    assert main() == 0


def check_complete():
    split, pairs = _run({})
    d = _diff(split, 'EEGNet minus two-stage', '+0.00')
    assert d['n'] == N_PIDS and d['n_missing'] == 0 and d['n_failed'] == 0, 'counts'
    assert pairs.empty, 'pairs listed without a reason'
    s = _subjects()
    x = (s['EEGNet'] - s['two-stage'])[s['key'] == '+0.00'].to_numpy()
    assert np.isclose(d['mean'], x.mean()) and np.allclose([d['ci_low'], d['ci_high']],
                                                           boot_ci(x)), 'estimate'


def check_onset_missing():
    # Participant 5 has no eligible trials at the last lead under kinematic onsets.
    split, pairs = _run({'two-stage, kinematic onsets': [('5', '+0.00')]})
    d = _diff(split, 'dataset onsets on common trials minus kinematic onsets', '+0.00', 'which')
    assert d['n'] == N_PIDS - 1 and d['n_missing'] == 1 and d['n_failed'] == 0, 'counts'
    assert np.isfinite(d['mean']), 'estimate dropped'
    r = pairs[pairs['estimator'].str.startswith('dataset onsets')].iloc[0]
    assert (r['pid'], r['key'], bool(r['failed'])) == ('5', '+0.00', False), 'pair listed'
    assert r['reason'] == 'no eligible trials for the reference', r['reason']
    other = _diff(split, 'dataset onsets on common trials minus kinematic onsets', '-0.50', 'which')
    assert other['n'] == N_PIDS and other['n_missing'] == 0, 'other lead touched'


def check_same_rows_missing():
    split, pairs = _run({'EEGNet': [('7', '+0.00')]})
    d = _diff(split, 'EEGNet minus two-stage', '+0.00')
    assert d['n_failed'] == 1 and np.isnan(d['mean']) and np.isnan(d['ci_low']), 'not failed'
    r = pairs[pairs['estimator'] == 'EEGNet minus two-stage'].iloc[0]
    assert r['reason'] == 'no estimate for the estimator' and bool(r['failed']), r['reason']
    assert np.isfinite(_diff(split, 'EEGNet minus two-stage', '-0.50')['mean']), 'other lead'


def check_failures():
    split, pairs = _run({}, nan=('conditional', '3', '-0.50'), rows=('conditional', '4', '+0.00'))
    for k, reason in (('-0.50', 'non-finite value'), ('+0.00', 'different evaluation rows')):
        d = _diff(split, 'conditional minus two-stage', k)
        assert d['n_failed'] == 1 and np.isnan(d['mean']), f'{k}: not failed'
        r = pairs[(pairs['estimator'] == 'conditional minus two-stage') & (pairs['key'] == k)]
        assert r['reason'].tolist() == [reason], r['reason'].tolist()


def check_names():
    names = set(tables.SPLITS) | {d[0] for d in tables.SPLIT_DIFFS}
    kinematic = [n for n in names if 'kinematic' in n]
    assert kinematic and not any('kinematic onsets, common' in n for n in kinematic), kinematic
    assert tables.SPLITS['two-stage, kinematic onsets'][2] == 'audit', 'not the audit labels'


def check_order():
    # The gain tables group integer participant IDs; the split tables read them as text.
    rng = np.random.default_rng(SEED)
    x = pd.DataFrame({'pid': np.arange(1, N_PIDS + 1), 'dI': rng.standard_normal(N_PIDS)})
    gain = x.groupby('pid')['dI'].sum().to_numpy()
    text = by_pid(x.assign(pid=x['pid'].astype(str)).sample(frac=1, random_state=SEED))
    assert text['pid'].tolist() == [str(p) for p in range(1, N_PIDS + 1)], 'numeric order'
    assert boot_ci(gain) == boot_ci(text['dI']) and flip_p(gain) == flip_p(text['dI']), \
        'interval or p differ'
    assert boot_ci(gain) != boot_ci(x.assign(pid=x['pid'].astype(str)).sort_values('pid')['dI']), \
        'text order gives the same draws: the check cannot tell'
    ids = pd.DataFrame({'pid': ['UP28', 'AV82', 'XP01', 'BS34D']})
    assert by_pid(ids)['pid'].tolist() == sorted(ids['pid']), 'text IDs'


def check_onset_trials():
    # Two participants, a training and a held-out run each; one kinematic-only trial in a training
    # run of participant 2.
    runs = [{'pid': p, 'ses': 1, 'run': r, 'held': r == 3, 'trials': 30, 'valid_dataset': 28,
             'valid_kinematic': 26 + (p == 2 and r == 1), 'valid_both': 26, 'dataset_only': 2,
             'kinematic_only': int(p == 2 and r == 1)} for p in (1, 2) for r in (1, 3)]
    for held, rest in ((True, 'training'), (False, 'development')):
        t = pd.DataFrame(runs).assign(held=lambda d: d['held'] & held)
        with tempfile.TemporaryDirectory() as tmp:
            t.to_csv(Path(tmp) / 'trial_overlap.csv', index=False)
            o = tables.onset_trials({'main.thapa.trial_overlap': Path(tmp)}).set_index(
                ['units', 'pid'])
        a = o.loc[(rest, 'all')]
        assert a['kinematic_only'] == 1 and not a['same_trials'], f'{rest}: all'
        assert o.loc[(rest, 1), 'same_trials'] and not o.loc[(rest, 2), 'same_trials'], rest
        if held:
            h = o.loc[('held out', 'all')]
            assert h['runs'] == 2 and h['trials'] == 60 and h['same_trials'], 'held out'
        else:
            assert 'held out' not in o.index.get_level_values(0), 'dev: held-out rows'
            assert a['runs'] == 4 and a['trials'] == 120, 'dev totals'


def _run(drop, nan=None, rows=None):
    # Split tables of every estimator in a temporary step folder, then the paired differences.
    s = _subjects()
    with tempfile.TemporaryDirectory() as tmp:
        dirs = {}
        for name, (where, analysis, sub) in tables.SPLITS.items():
            d = Path(tmp) / analysis
            (d / sub).mkdir(parents=True, exist_ok=True)
            dirs[f'main.{where}.{analysis}'] = d
            keys = KEYS if name == 'EEGNet' else PRE_KEYS
            ds = 'thapa'
            t = s[s['key'].isin(keys)].assign(binning='w50', dataset=ds,
                                              dI=s[name] + 0.1, when=0.1, which=s[name],
                                              n_trials=20, n_pos=40)
            for pid, k in drop.get(name, []):
                t = t[~((t['pid'] == pid) & (t['key'] == k))]
            for bad, col, value in ((nan, 'which', np.nan), (rows, 'n_trials', 19)):
                if bad and bad[0] == name:
                    t.loc[(t['pid'] == bad[1]) & (t['key'] == bad[2]), col] = value
            t.to_csv(d / sub / f'subject_split_{ds}.csv', index=False)
            g = [{'binning': 'w50', 'key': k, 'n': len(x), **{f'{q}{e}': f(x[q])
                  for q in ('dI', 'which') for e, f in (('', np.mean), ('_lo', np.min),
                                                        ('_hi', np.max))}}
                 for k, x in t.groupby('key')]
            pd.DataFrame(g).to_csv(d / sub / f'group_split_{ds}.csv', index=False)
        return tables.split_table(dirs)


def _subjects():
    # Which-trial terms per participant and lead for every estimator, participants as text.
    rng = np.random.default_rng(SEED)
    rows = [{'pid': str(p), 'key': k} for p in range(1, N_PIDS + 1) for k in PRE_KEYS]
    s = pd.DataFrame(rows)
    for name in tables.SPLITS:
        s[name] = rng.standard_normal(len(s))
    return s


def _diff(split, estimator, key, quantity='which'):
    r = split[(split['estimator'] == estimator) & (split['key'] == key)
              & (split['quantity'] == quantity)]
    assert len(r) == 1, f'{estimator} {key}: {len(r)} rows'
    return r.iloc[0]


if __name__ == '__main__':
    sys.exit(main())

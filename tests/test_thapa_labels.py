import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from onset_gain import thapa
from onset_gain.config import PRE_ONSET

# Thapa scripts on the import path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'main' / 'thapa'))

import trial_overlap  # noqa: E402

# Synthetic Thapa trials covering each way the dataset and audit labels can disagree: onset and
# audit onset after the tone, in s; NaN where missing.
GAP    = 20.0 # s, between tones
FIRST  = 15.0 # s, first tone
TRIALS = [
    # onset, audit, discard, valid under both
    (1.00, 0.90, False, True),    # both valid
    (1.00, np.nan, False, False), # no audit onset
    (0.50, 0.05, False, False),   # audit false start
    (1.00, 0.90, True, False),    # discarded
    (0.05, 0.30, False, False),   # dataset false start, audit valid
    (np.nan, 0.80, False, False), # no dataset onset, audit valid
    (1.20, 1.10, False, True),    # both valid
]


def main():
    checks = [('common: valid only where both the dataset and the audit labels are valid',
               check_intersection),
              ('common: dataset onsets, every other column as the dataset labels', check_columns),
              ('dataset and audit labels: as before', check_unchanged),
              ('common with held-out events: the same intersection on their trials',
               check_test_rows),
              ('common: positive grid points only before the onsets of common trials',
               check_grid),
              ('overlap: counts per run, held-out runs marked under each holdout', check_overlap)]
    bad = 0
    for name, check in checks:
        try:
            with tempfile.TemporaryDirectory() as tmp:
                check(Path(tmp))
            print(f'PASS  {name}')
        except AssertionError as e:
            bad += 1
            print(f'FAIL  {name}: {e}')
    print(f'{len(checks) - bad}/{len(checks)} passed')
    return int(bad > 0)


def test_thapa_labels():
    assert main() == 0


def check_intersection(tmp):
    d, a, c = _read(tmp)
    want = np.array([t[3] for t in TRIALS])
    assert np.array_equal(c['valid'].to_numpy(), want), 'common validity'
    assert np.array_equal(c['valid'].to_numpy(), d['valid'].to_numpy() & a['valid'].to_numpy()), \
        'not the intersection'
    assert (a['valid'] & ~d['valid']).sum() == 2, 'audit-only trials missing from the case'


def check_columns(tmp):
    d, _, c = _read(tmp)
    assert np.array_equal(c['onset'].to_numpy(), d['onset'].to_numpy(), equal_nan=True), 'onsets'
    pd.testing.assert_frame_equal(c.drop(columns='valid'), d.drop(columns='valid'))


def check_unchanged(tmp):
    d, a, _ = _read(tmp)
    raw = pd.read_csv(tmp / 'events_sub01.csv')
    pd.testing.assert_frame_equal(d, raw)
    pd.testing.assert_frame_equal(a, thapa.audit_labels(raw))
    assert np.array_equal(a['onset'].to_numpy(), raw['audit_onset'].to_numpy(), equal_nan=True)


def check_test_rows(tmp):
    _write(tmp)
    _table(run=2, first=FIRST + GAP * len(TRIALS)).to_csv(tmp / 'events_test_sub01.csv',
                                                         index=False)
    d, a, c = (thapa.read_events(tmp, 1, x, test=True) for x in ('dataset', 'audit', 'common'))
    assert len(c) == 2 * len(TRIALS) and c['test'].eq(True).sum() == len(TRIALS), 'rows'
    assert np.array_equal(c['valid'].to_numpy(), d['valid'].to_numpy() & a['valid'].to_numpy())
    assert c.loc[c['test'].eq(True), 'valid'].sum() == 2, 'held-out common trials'


def check_grid(tmp):
    _, _, c = _read(tmp)
    duration = FIRST + GAP * len(TRIALS) + 5.0
    t, label = thapa.label_times(duration, c, 'all')
    want = np.zeros(len(t), bool)
    for onset in c.loc[c['valid'], 'onset']:
        want |= (t >= onset - PRE_ONSET) & (t < onset)
    assert np.array_equal(label == 1, want), 'positive grid points'
    for onset in c.loc[~c['valid'], 'onset'].dropna():
        assert not (label[(t >= onset - PRE_ONSET) & (t < onset)] == 1).any(), \
            'positives before an excluded trial'


def check_overlap(tmp):
    # Dataset valid: trials 1, 2, 3, 7; audit valid: 1, 5, 6, 7.
    _write(tmp)
    _table(run=2, first=FIRST + GAP * len(TRIALS)).to_csv(tmp / 'events_test_sub01.csv',
                                                         index=False)
    want = {'trials': 7, 'valid_dataset': 4, 'valid_kinematic': 4, 'valid_both': 2,
            'dataset_only': 2, 'kinematic_only': 2}
    dev = trial_overlap.overlap(tmp, [1])
    assert dev['run'].tolist() == [1] and not dev['held'].any(), 'dev: runs or held'
    assert all(dev[c].iloc[0] == n for c, n in want.items()), dev.to_dict('records')
    test = trial_overlap.overlap(tmp, [1], 'test')
    assert test['run'].tolist() == [1, 2] and test['held'].tolist() == [False, True], 'test runs'
    assert all((test[c] == n).all() for c, n in want.items()), 'test counts'
    pd.DataFrame({'participant': [1], 'run': [1]}).to_csv(tmp / 'pseudo.csv', index=False)
    pseudo = trial_overlap.overlap(tmp, [1], str(tmp / 'pseudo.csv'))
    assert pseudo['held'].tolist() == [True] and len(pseudo) == 1, 'pseudo held-out run'


def _read(tmp):
    _write(tmp)
    return [thapa.read_events(tmp, 1, x) for x in ('dataset', 'audit', 'common')]


def _write(tmp):
    _table().to_csv(tmp / 'events_sub01.csv', index=False)


def _table(run=1, first=FIRST):
    # Dataset validity as the event preparation sets it.
    tone = first + GAP * np.arange(len(TRIALS))
    onset, audit, discard, _ = (np.array(x) for x in zip(*TRIALS))
    end = tone + 4.0
    ev = pd.DataFrame({'sub': 1, 'ses': 1, 'mat_run': run, 'run': run,
                       'trial': np.arange(1, len(TRIALS) + 1), 'tone': tone, 'end': end,
                       'onset': tone + onset, 'discard': discard.astype(bool), 'manual': False,
                       'target': 1.0})
    ev = thapa._validity(ev)
    return ev.assign(audit_onset=tone + audit, ret_found=True, ret_start=end + 1.0,
                     ret_end=end + 3.0)


if __name__ == '__main__':
    sys.exit(main())

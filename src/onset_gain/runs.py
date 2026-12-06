from pathlib import Path

import numpy as np
import pandas as pd

from . import kueper, thapa, way
from .config import MIN_RT
from .features import emg_features
from .online import prep_windows as way_prep_windows
from .slots import AFTER, risk_segments
from .timing import EVAL_WINDOWS, THAPA_RESTS, time_since, time_since_on

# Held-out units at unblinding.
TEST = 'test'


def load_runs(dataset, data_root, pid, events=None, labels=None, causal=False, holdout=None):
    units  = LOADERS[dataset](Path(data_root), pid, events, labels, causal, holdout == TEST)
    pseudo = pseudo_runs(holdout, pid)
    for r, u in units.items():
        u['t_onsets'] = u['moves']['onset'][u['moves']['valid']]
        u['holdout']  = u['holdout'] or r in pseudo
    if holdout is not None and not held_out(units):
        raise ValueError(f'{pid}: no held-out runs')
    return units


def pseudo_runs(holdout, pid):
    # Dev runs held out as a pseudo test set, from a csv of participant and run.
    if holdout in (None, TEST):
        return set()
    s = pd.read_csv(holdout, dtype={'participant': str})
    return {int(r) for r in s.loc[s['participant'] == str(pid), 'run']}


def folds(runs, held=()):
    # Outer folds: each run held out in turn, or each held-out unit against all other runs.
    dev = [r for r in sorted(runs) if r not in held]
    if held:
        return [(h, dev) for h in sorted(held)]
    return [(h, [r for r in dev if r != h]) for h in dev]


def held_out(units):
    return {r for r, u in units.items() if u['holdout']}


def _way(root, pid, events, labels, causal, test):
    pdir  = root / f'P{pid}'
    lifts = way.load_lifts(pdir, pid, labels or way.MAIN_LABELS, test)
    leds  = way.load_led_off(pdir, pid)
    units = {}
    dev, test_runs = way.split_runs(lifts)
    for run in dev + (test_runs if test else []):
        series   = way.load_series(pdir, pid, run)
        duration = min(len(series['eeg']['sig']) / series['eeg']['fs'],
                       len(series['emg']['sig']) / series['emg']['fs'])
        ev  = lifts[lifts['run'] == run].reset_index(drop=True)
        led = leds[leds['run'] == run]
        t, label = way.label_times(duration, ev, 'all')
        tf_led, state = time_since_on(t, led['led_on'], led['led_off'])
        moves = {'start': way.mask_start(ev).to_numpy(), 'onset': ev['hand_start'].to_numpy(),
                 'hi': (ev['hand_stop'] + AFTER).to_numpy(),
                 'valid': (ev['hand_start'].notna() & (ev['rt'] >= MIN_RT)).to_numpy(),
                 'drop': np.zeros(len(ev), bool)}
        units[run] = {
            't': t, 'label': label, 'eeg': series['eeg'], 'eog': None,
            'emg': emg_features(series['emg'], t, causal),
            'time': pd.DataFrame({'tf_led_on': state, 'tf_led': tf_led,
                                  'tf_ledoff': time_since(t, led['led_off'], 0.0)}),
            'moves': moves, 'rs': risk_segments(t, moves, duration),
            'preps': {name: way_prep_windows(ev, t, pre, post, guard)
                      for name, (pre, post, guard) in EVAL_WINDOWS['way'].items()},
            'holdout': run in test_runs and test}
    return units


def _thapa(root, pid, events, labels, causal, test):
    units = {}
    for (ses, run), ev in thapa.read_events(events, pid, labels, test).groupby(['ses', 'run']):
        ev = ev.sort_values('tone').reset_index(drop=True)
        d  = thapa.load_run(root, pid, ses, run)
        t, label = thapa.label_times(d['duration'], ev, 'all')
        tf_tone, state = time_since_on(t, ev['tone'], ev['end'])
        valid = ev['valid'].to_numpy(bool)
        nxt   = np.r_[ev['tone'].to_numpy()[1:], np.inf]
        found = ev['ret_found'].astype(bool).to_numpy()
        moves = {'start': np.where(valid, ev['onset'], np.fmin(ev['tone'], ev['onset'])),
                 'onset': ev['onset'].to_numpy(),
                 'hi': np.where(found, np.fmax(ev['end'], ev['ret_end'] + AFTER),
                                np.fmax(ev['end'], nxt - thapa.NO_RETURN_END)),
                 'valid': valid, 'drop': np.zeros(len(ev), bool)}
        units[int(run)] = {
            't': t, 'label': label, 'eeg': d['eeg'], 'eog': d['eog'], 'emg': None,
            'time': pd.DataFrame({'tf_cue': state, 'tf_tone': tf_tone,
                                  'tf_end': time_since(t, ev['end'], 0.0)}),
            'moves': moves, 'rs': risk_segments(t, moves, d['duration']),
            'preps': {name: thapa.prep_windows(ev, t, pre, post)
                      for name, (pre, post, _) in EVAL_WINDOWS['thapa'].items()},
            'rest_labels': {rest: thapa.label_times(d['duration'], ev, rest)[1]
                            for rest in THAPA_RESTS},
            'holdout': test and bool(ev['test'].eq(True).any())}
    return units


def _kueper(root, pid, events, labels, causal, test):
    units = {}
    for r in kueper.dev_sets(pd.read_csv(events), pid, test).itertuples():
        d  = kueper.load_set(root, r.file)
        mk = d['markers']
        mv = kueper.movements(mk, 's22')
        t, label = kueper.label_times(d['duration'], mv, mk)
        moves = {'start': np.fmin(mv['onset'].fillna(mv['s22']), mv['s22']).to_numpy(),
                 'onset': mv['onset'].to_numpy(),
                 'hi': mv['push'].fillna(mv['s22'] + kueper.NO_PUSH).to_numpy() + AFTER,
                 'valid': mv['valid'].to_numpy(bool), 'drop': mv['error'].to_numpy(bool)}
        extra = [(x + kueper.EXTRA_SPAN[0], x + kueper.EXTRA_SPAN[1])
                 for x in kueper.marker_times(mk, kueper.EXTRA)]
        units[int(r.set)] = {
            't': t, 'label': label, 'eeg': d['eeg'], 'eog': None, 'emg': None,
            'time': pd.DataFrame({'tf_push': kueper.since_push(t, mk)}),
            'moves': moves,
            'rs': risk_segments(t, moves, d['duration'], extra,
                                kueper.marker_times(mk, kueper.ERROR)),
            'preps': {name: kueper.prep_windows(mv, mk, t, pre, post)
                      for name, (pre, post, _) in EVAL_WINDOWS['kueper'].items()},
            'holdout': r.split == TEST}
    return units


# Loaders: one unit per dev run with grid, labels, time features, signals, movements, risk
# segments and event windows; EMG as features, EOG raw.
LOADERS = {'way': _way, 'thapa': _thapa, 'kueper': _kueper}

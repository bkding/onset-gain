from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import kueper, thapa
from .config import BLOCK_GAP, G_CUE_GUARD, N_BLOCKS, WINDOWS, WINDOW_G
from .evaluation import MAX_ITER, TOL
from .features import eeg_features, emg_features
from .ica import clean
from .online import prep_windows as way_prep_windows
from .way import label_times as way_label_times
from .way import load_led_off, load_lifts, load_series, select_test_runs

# Time features.
TIME_CAP = 15.0 # s, time variables truncated here
N_KNOTS  = 5

# Knot quantiles of restricted cubic splines (Harrell 2015, Table 2.3).
KNOT_QUANTILES = {3: (0.10, 0.50, 0.90),
                  4: (0.05, 0.35, 0.65, 0.95),
                  5: (0.05, 0.275, 0.50, 0.725, 0.95),
                  6: (0.05, 0.23, 0.41, 0.59, 0.77, 0.95),
                  7: (0.025, 0.1833, 0.3417, 0.50, 0.6583, 0.8167, 0.975)}

# Time features per dataset: (value, state defining where the value is set).
TIME_SPEC = {'way':    (('tf_led', 'tf_led_on'), ('tf_ledoff', None)),
             'thapa':  (('tf_tone', 'tf_cue'), ('tf_end', None)),
             'kueper': (('tf_push', None),)}
STATES    = {'way': ('tf_led_on',), 'thapa': ('tf_cue',), 'kueper': ()}

# Models: name -> (time features, feature prefixes).
MODELS = {'Time':                (True, ()),
          'EEG':                 (False, ('eeg_',)),
          'Time+EEG':            (True, ('eeg_',)),
          'EMG':                 (False, ('emg_',)),
          'EEG+EMG':             (False, ('eeg_', 'emg_')),
          'Time+EMG':            (True, ('emg_',)),
          'Time+EEG+EMG':        (True, ('eeg_', 'emg_')),
          'Time+EEG-offset':     (True, ('eeg_',)),
          'Time+EMG-offset':     (True, ('emg_',)),
          'Time+EEG+EMG-offset': (True, ('eeg_', 'emg_'))}

# Event windows: name -> (before, after, cue guard).
EVAL_WINDOWS = {'way':    {'B': (*WINDOWS['B'], None), 'A': (*WINDOWS['A'], None),
                           'G': (*WINDOW_G, G_CUE_GUARD)},
                'thapa':  {'B': (*WINDOWS['B'], None), 'A': (*WINDOWS['A'], None)},
                'kueper': {'B': (*WINDOWS['B'], None), 'A': (*WINDOWS['A'], None)}}

# Thapa rests for the extra single-feature table.
THAPA_RESTS = ('pre', 'post', 'all')


class SplineTime(BaseEstimator, TransformerMixin):
    def __init__(self, spec=(), n_knots=N_KNOTS, clip=False):
        self.spec    = spec
        self.n_knots = n_knots
        self.clip    = clip


    def fit(self, X, y=None):
        self.knots_, self.range_ = [], []
        for value, state in self.spec:
            x = np.minimum(np.asarray(X[value], float), TIME_CAP)
            self.range_.append((np.nanmin(x), np.nanmax(x)))
            if state is not None:
                x = x[np.asarray(X[state]) > 0]
            self.knots_.append(rcs_knots(x, self.n_knots))
        return self


    def transform(self, X):
        out = []
        for (value, _), knots, (lo, hi) in zip(self.spec, self.knots_, self.range_):
            x = np.minimum(np.asarray(X[value], float), TIME_CAP)
            if self.clip:
                x = np.clip(x, lo, hi)
            out.append(rcs_basis(x, knots))
        return np.column_stack(out)


def rcs_knots(x, k):
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.array([])
    q = KNOT_QUANTILES.get(k, tuple(np.linspace(0.025, 0.975, k)))
    return np.unique(np.quantile(x, q))


def rcs_basis(x, knots):
    # Linear term plus k - 2 restricted cubic terms, linear beyond the outer knots.
    x = np.asarray(x, float)
    if len(knots) < 3:
        return x[:, None]
    t, k = knots, len(knots)
    cube = lambda u: np.clip(u, 0, None) ** 3
    cols = [x]
    for j in range(k - 2):
        cols.append((cube(x - t[j])
                     - cube(x - t[k - 2]) * (t[k - 1] - t[j]) / (t[k - 1] - t[k - 2])
                     + cube(x - t[k - 1]) * (t[k - 2] - t[j]) / (t[k - 1] - t[k - 2]))
                    / (t[k - 1] - t[0]) ** 2)
    return np.column_stack(cols)


def make_timing_model(c, spec, other_cols, n_knots=N_KNOTS, class_weight='balanced', clip=False):
    needed = sorted({v for v, _ in spec} | {s for _, s in spec if s is not None})
    parts  = [('time', SplineTime(tuple(spec), n_knots, clip), needed)] if spec else []
    if other_cols:
        parts.append(('other', 'passthrough', list(other_cols)))
    return make_pipeline(
        ColumnTransformer(parts),
        StandardScaler(),
        LogisticRegression(C=c, class_weight=class_weight, max_iter=MAX_ITER, tol=TOL),
    )


class OffsetModel(BaseEstimator, ClassifierMixin):
    # Time model logit with a free, unpenalized weight; only the added features are penalized.
    def __init__(self, c=1.0, c_time=1.0, spec=(), states=(), cols=(), n_knots=N_KNOTS):
        self.c       = c
        self.c_time  = c_time
        self.spec    = spec
        self.states  = states
        self.cols    = cols
        self.n_knots = n_knots


    def fit(self, X, y):
        y = np.asarray(y, float)
        self.time_   = make_timing_model(self.c_time, self.spec, list(self.states),
                                         self.n_knots).fit(X, y)
        self.scaler_ = StandardScaler().fit(X[list(self.cols)])
        o = self.time_.decision_function(X)
        Z = self.scaler_.transform(X[list(self.cols)])
        sw = np.where(y == 1, len(y) / (2 * y.sum()), len(y) / (2 * (len(y) - y.sum())))
        sg = 2 * y - 1

        o  = (o - o.mean()) / max(o.std(), 1e-12)
        self.o_scale_ = (self.time_.decision_function(X).mean(),
                         max(self.time_.decision_function(X).std(), 1e-12))

        # Balanced, L2-penalized logistic loss in the scaling of LogisticRegression.
        def loss(theta):
            w, a, b = theta[:-2], theta[-2], theta[-1]
            m    = sg * (a * o + Z @ w + b)
            g    = -sw * sg * expit(-m)
            return (self.c * np.sum(sw * np.logaddexp(0, -m)) + 0.5 * w @ w,
                    np.r_[self.c * (Z.T @ g) + w, self.c * (o @ g), self.c * g.sum()])

        res = minimize(loss, np.r_[np.zeros(Z.shape[1]), 1.0, 0.0], jac=True,
                       method='L-BFGS-B', options={'maxiter': MAX_ITER, 'gtol': TOL})
        self.coef_, self.a_, self.intercept_ = res.x[:-2], res.x[-2], res.x[-1]
        self.n_iter_ = res.nit
        self.classes_ = np.array([0, 1])
        return self


    def decision_function(self, X):
        o = (self.time_.decision_function(X) - self.o_scale_[0]) / self.o_scale_[1]
        return (self.a_ * o + self.scaler_.transform(X[list(self.cols)]) @ self.coef_
                + self.intercept_)


    def predict_proba(self, X):
        p = expit(self.decision_function(X))
        return np.column_stack([1 - p, p])


def state_between(t, on, off):
    # 1 between each on and its off; an on without an off is still on.
    on, off = np.asarray(on, float), np.asarray(off, float)
    ok      = np.isfinite(on)
    on, off = on[ok], np.where(np.isnan(off[ok]), np.inf, off[ok])
    return ((t[:, None] >= on) & (t[:, None] < off)).any(axis=1).astype(float)


def time_since(t, times, origin=0.0):
    # Time since the latest event at or before t; time since origin before the first.
    times = np.sort(np.asarray(times, float)[np.isfinite(times)])
    k     = np.searchsorted(times, t, side='right') - 1
    return np.where(k >= 0, t - times[np.clip(k, 0, None)] if len(times) else 0.0, t - origin)


def time_since_on(t, on, off):
    # Time since the current on event while on, 0 otherwise.
    state = state_between(t, on, off)
    return np.where(state > 0, time_since(t, on), 0.0), state


def load_way(args, pid):
    pdir      = Path(args.data_root) / f'P{pid}'
    labels    = args.labels or 'audit'
    events    = load_lifts(pdir, pid, labels)
    test_runs = select_test_runs(load_lifts(pdir, pid))
    leds      = load_led_off(pdir, pid)
    units = {}
    for run in sorted(int(r) for r in events['run'].unique() if r not in test_runs):
        series   = load_series(pdir, pid, run)
        duration = min(len(series['eeg']['sig']) / series['eeg']['fs'],
                       len(series['emg']['sig']) / series['emg']['fs'])
        ev       = events[events['run'] == run]
        led      = leds[leds['run'] == run]
        t, label = way_label_times(duration, ev, 'all')
        tf_led, state = time_since_on(t, led['led_on'], led['led_off'])
        timef = pd.DataFrame({'tf_led_on': state, 'tf_led': tf_led,
                              'tf_ledoff': time_since(t, led['led_off'], 0.0)})
        units[run] = {'t': t, 'label': label, 'time': timef, 'eeg': series['eeg'],
                      'fixed': emg_features(series['emg'], t), 'eog': None,
                      'preps': {name: way_prep_windows(ev, t, pre, post, guard)
                                for name, (pre, post, guard) in EVAL_WINDOWS['way'].items()}}
    return units


def load_thapa(args, pid):
    ev_all = _thapa_events(Path(args.events), pid, args.labels)
    units  = {}
    for (ses, run), ev in ev_all.groupby(['ses', 'run']):
        ev = ev.sort_values('tone').reset_index(drop=True)
        d  = thapa.load_run(Path(args.data_root), pid, ses, run)
        t, label = thapa.label_times(d['duration'], ev, 'all')
        tf_tone, state = time_since_on(t, ev['tone'], ev['end'])
        timef = pd.DataFrame({'tf_cue': state, 'tf_tone': tf_tone,
                              'tf_end': time_since(t, ev['end'], 0.0)})
        rest_labels = {rest: thapa.label_times(d['duration'], ev, rest)[1] for rest in THAPA_RESTS}
        units[run] = {'t': t, 'label': label, 'time': timef, 'eeg': d['eeg'], 'eog': d['eog'],
                      'fixed': None, 'rest_labels': rest_labels,
                      'preps': {name: thapa.prep_windows(ev, t, pre, post)
                                for name, (pre, post, _) in EVAL_WINDOWS['thapa'].items()}}
    return units


def load_kueper(args, pid):
    split = pd.read_csv(args.events)
    dev   = split[(split['participant'] == pid) & (split['split'] == 'dev')]
    units = {}
    for r in dev.itertuples():
        d  = kueper.load_set(Path(args.data_root), r.file)
        mv = kueper.movements(d['markers'], 's22')
        t, label = kueper.label_times(d['duration'], mv, d['markers'])
        timef = pd.DataFrame({'tf_push': kueper.since_push(t, d['markers'])})
        units[int(r.set)] = {'t': t, 'label': label, 'time': timef, 'eeg': d['eeg'], 'eog': None,
                             'fixed': None,
                             'preps': {name: kueper.prep_windows(mv, d['markers'], t, pre, post)
                                       for name, (pre, post, _) in EVAL_WINDOWS['kueper'].items()}}
    return units


def unit_features(unit, cleaner):
    eeg = unit['eeg'] if cleaner is None else clean(unit['eeg'], cleaner, unit['eog'])
    parts = [eeg_features(eeg, unit['t']), unit['time'].reset_index(drop=True)]
    if unit['fixed'] is not None:
        parts.insert(1, unit['fixed'].reset_index(drop=True))
    return pd.concat(parts, axis=1)


def model_builder(dataset, name, columns, n_knots, c_time=None):
    use_time, prefixes = MODELS[name]
    other = [c for c in columns if c.startswith(prefixes)] if prefixes else []
    if name.endswith('-offset'):
        assert c_time is not None, 'run the Time model before offset models'
        return lambda c: OffsetModel(c, c_time, TIME_SPEC[dataset], STATES[dataset], tuple(other),
                                     n_knots)
    if use_time:
        other += list(STATES[dataset])
    spec = TIME_SPEC[dataset] if use_time else ()
    return lambda c: make_timing_model(c, spec, other, n_knots)


def oof_scores(units, X, train_runs, build, c):
    # Out-of-fold scores on the training runs: leave one run out, or blocks of a single run.
    if len(train_runs) >= 2:
        out = {}
        for j in train_runs:
            W = train_windows(units, X, [r for r in train_runs if r != j])
            out[j] = build(c).fit(W, W['label']).predict_proba(X[j])[:, 1]
        return out
    j     = train_runs[0]
    t     = units[j]['t']
    W     = unit_windows(units[j], X[j])
    edges = np.linspace(t.min(), t.max() + 1e-9, N_BLOCKS + 1)
    block = np.clip(np.searchsorted(edges, t, side='right') - 1, 0, N_BLOCKS - 1)
    wb    = np.clip(np.searchsorted(edges, W['t'].to_numpy(), side='right') - 1, 0, N_BLOCKS - 1)
    near  = np.min(np.abs(W['t'].to_numpy()[:, None] - edges[None, 1:-1]), axis=1) < BLOCK_GAP / 2
    out   = np.empty(len(t))
    for b in range(N_BLOCKS):
        fit = W[(wb != b) & ~near]
        out[block == b] = build(c).fit(fit, fit['label']).predict_proba(X[j][block == b])[:, 1]
    return {j: out}


def unit_windows(unit, X, label=None):
    label = unit['label'] if label is None else label
    keep  = label >= 0
    return X[keep].assign(label=label[keep], t=unit['t'][keep]).reset_index(drop=True)


def train_windows(units, X, train_runs, rest=None):
    parts = []
    for r in train_runs:
        label = None if rest is None else units[r]['rest_labels'][rest]
        parts.append(unit_windows(units[r], X[r], label).assign(grp=r))
    W = pd.concat(parts, ignore_index=True)
    return W if len(train_runs) >= 2 else _blocks(W)


def _thapa_events(events_dir, sub, labels):
    ev = pd.read_csv(events_dir / f'events_sub{sub:02d}.csv')
    return thapa.audit_labels(ev) if labels == 'audit' else ev


def _blocks(W):
    # Contiguous time blocks of the single training run, with gaps dropped.
    t     = W['t'].to_numpy()
    edges = np.linspace(t.min(), t.max() + 1e-9, N_BLOCKS + 1)
    block = np.clip(np.searchsorted(edges, t, side='right') - 1, 0, N_BLOCKS - 1)
    near  = np.min(np.abs(t[:, None] - edges[None, 1:-1]), axis=1) < BLOCK_GAP / 2
    return W.assign(grp=block)[~near].reset_index(drop=True)


# Loaders: one unit per dev run with grid, labels, time features, raw EEG and event windows.
LOADERS = {'way': load_way, 'thapa': load_thapa, 'kueper': load_kueper}

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import G_CUE_GUARD, N_BLOCKS, WINDOWS, WINDOW_G
from .evaluation import MAX_ITER, TOL, block_ids
from .features import eeg_features
from .ica import clean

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
STATES    = {ds: tuple(s for _, s in spec if s) for ds, spec in TIME_SPEC.items()}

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
        raw = self.time_.decision_function(X)
        Z = self.scaler_.transform(X[list(self.cols)])
        sw = np.where(y == 1, len(y) / (2 * y.sum()), len(y) / (2 * (len(y) - y.sum())))
        sg = 2 * y - 1

        self.o_scale_ = (raw.mean(), max(raw.std(), 1e-12))
        o = (raw - self.o_scale_[0]) / self.o_scale_[1]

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


def unit_features(unit, cleaner, causal=False):
    eeg = clean(unit['eeg'], cleaner, unit['eog'])
    parts = [eeg_features(eeg, unit['t'], causal=causal), unit['time'].reset_index(drop=True)]
    if unit['emg'] is not None:
        parts.insert(1, unit['emg'].reset_index(drop=True))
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
    j    = train_runs[0]
    t    = units[j]['t']
    W    = unit_windows(units[j], X[j])
    keep = units[j]['label'] >= 0
    out  = np.empty(len(t))
    block, gap = block_ids(t)
    wb, near   = block[keep], gap[keep]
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


def _blocks(W):
    # Contiguous time blocks of the single training run, with gaps dropped.
    block, near = block_ids(W['t'].to_numpy())
    return W.assign(grp=block)[~near].reset_index(drop=True)

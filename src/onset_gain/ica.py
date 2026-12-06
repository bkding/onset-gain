from pathlib import Path

import mne
import numpy as np
import scipy.signal

from .features import eeg_features

# Fitting copy, used only to estimate the cleaning matrix.
F_HIGHPASS = 1.0          # Hz, ICA fitting copy
F_REGRESS  = (0.05, 30.0) # Hz, EOG regression copy
FIT_FS     = 100.0        # Hz, target rate of the fitting copy
EDGE       = 1.0          # s, trimmed at both run ends after filtering
SEED       = 0

# Component selection after Thapa 2025: share of the summed squared correlation.
SSC_SHARE = 0.15
R2_ANY    = 0.15 # per-reference squared correlation, diagnostic only

# ICA algorithm.
METHOD = 'fastica'


def fit_copy(x, fs, band=None):
    # Zero-phase filtering and decimation of one run.
    if band is None:
        sos = scipy.signal.butter(4, F_HIGHPASS, btype='highpass', fs=fs, output='sos')
    else:
        sos = scipy.signal.butter(2, band, btype='bandpass', fs=fs, output='sos')
    y    = scipy.signal.sosfiltfilt(sos, x, axis=0)
    step = max(int(fs // FIT_FS), 1)
    if step > 1:
        y = scipy.signal.decimate(y, step, axis=0, ftype='fir', zero_phase=True)
    edge = int(round(EDGE * fs / step))
    return y[edge:len(y) - edge], fs / step


def fit_ica(eeg_runs, ref_runs, fs, names, car):
    # Fitting copies of the training runs: EEG (average reference) and references.
    xs, rs = [], []
    for x, r in zip(eeg_runs, ref_runs):
        x = x - x.mean(axis=1, keepdims=True) if car else x
        xf, fs_fit = fit_copy(x, fs)
        rf, _      = fit_copy(r, fs)
        xs.append(xf)
        rs.append(rf)
    X, R = np.vstack(xs), np.vstack(rs)
    rank = int(min(X.shape[1] - 1, np.linalg.matrix_rank(np.cov(X.T), tol=1e-6 *
                                                         np.trace(np.cov(X.T)) / X.shape[1])))

    info = mne.create_info(list(names), fs_fit, 'eeg')
    raw  = mne.io.RawArray(X.T * 1e-6, info, verbose='error')
    ica  = mne.preprocessing.ICA(n_components=rank, method=METHOD, random_state=SEED,
                                 max_iter='auto', verbose='error')
    ica.fit(raw, verbose='error')

    # Squared correlation of each component with each reference.
    S   = ica.get_sources(raw).get_data().T
    r   = _corr(S, R)
    ssc = (r ** 2).sum(axis=1)
    share   = ssc / ssc.sum()
    exclude = np.flatnonzero(share >= SSC_SHARE)
    ica.exclude = [int(k) for k in exclude]
    A, b = _affine(ica, info)
    return {'A': A, 'b': b, 'B': np.zeros((R.shape[1], len(names))), 'names': np.array(names),
            'car': car, 'exclude': exclude, 'share': share, 'r': r, 'rank': rank,
            'n_iter': int(getattr(ica, 'n_iter_', -1)),
            'n_r2_any': int(((r ** 2) >= R2_ANY).any(axis=1).sum()), 'method': METHOD}


def fit_regression(eeg_runs, eog_runs, fs, names, car):
    # Least-squares EOG weights per EEG channel on band-passed training copies.
    xs, es = [], []
    for x, e in zip(eeg_runs, eog_runs):
        x = x - x.mean(axis=1, keepdims=True) if car else x
        xs.append(fit_copy(x, fs, F_REGRESS)[0])
        es.append(fit_copy(e, fs, F_REGRESS)[0])
    X, E = np.vstack(xs), np.vstack(es)
    B    = np.linalg.lstsq(E, X, rcond=None)[0]
    return {'A': np.eye(len(names)), 'b': np.zeros(len(names)), 'B': B,
            'names': np.array(names), 'car': car}


def clean(eeg, cleaner, eog=None):
    if cleaner is None:
        return eeg
    assert list(eeg['names']) == [str(n) for n in cleaner['names']]
    x = eeg['sig'] - eeg['sig'].mean(axis=1, keepdims=True) if cleaner['car'] else eeg['sig']
    y = x @ cleaner['A'].T + cleaner['b']
    if np.any(cleaner['B']):
        y = y - eog['sig'] @ cleaner['B']
    return {**eeg, 'sig': y}


def save_cleaner(path, cleaner):
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in cleaner.items()})


def clean_features(d, cleaner, region='central', causal=False):
    # EEG feature columns of one run recomputed with the cleaner of a fold.
    X   = d['X'].copy()
    eeg = eeg_features(clean(d['eeg'], cleaner, d.get('eog')), d['t'], region, causal=causal)
    X[eeg.columns] = eeg.to_numpy()
    return {**d, 'X': X}


def load_cleaner(ica_dir, pid, held):
    if ica_dir is None:
        return None
    z = np.load(Path(ica_dir) / f'cleaner_{pid}_{held}.npz')
    return {'A': z['A'], 'b': z['b'], 'B': z['B'], 'names': z['names'], 'car': bool(z['car'])}


def residual_corr(eeg, refs, fs, cleaner, skip=(), car=False, eog=None):
    # Mean absolute correlation of EEG channels with the references, before and after.
    x  = eeg['sig'] - eeg['sig'].mean(axis=1, keepdims=True) if car else eeg['sig']
    y  = clean(eeg, cleaner, eog)['sig']
    keep = [i for i, n in enumerate(eeg['names']) if n.lower() not in {s.lower() for s in skip}
            and np.std(x[:, i]) > 0]
    rf = fit_copy(refs, fs)[0]
    before = np.abs(_corr(fit_copy(x[:, keep], fs)[0], rf))
    after  = np.abs(_corr(fit_copy(y[:, keep], fs)[0], rf))
    return before.mean(), after.mean(), before.max(axis=1).mean(), after.max(axis=1).mean()


def _affine(ica, info):
    # Cleaning as y = A x + b, read off by applying the ICA to unit inputs.
    n    = len(info['ch_names'])
    unit = 1e-6
    data = np.hstack([np.zeros((n, 1)), np.eye(n) * unit])
    out  = ica.apply(mne.io.RawArray(data, info, verbose='error'), verbose='error').get_data()
    b    = out[:, 0]
    return (out[:, 1:] - b[:, None]) / unit, b / unit


def _corr(a, b):
    a = (a - a.mean(axis=0)) / np.clip(a.std(axis=0), 1e-12, None)
    b = (b - b.mean(axis=0)) / np.clip(b.std(axis=0), 1e-12, None)
    return a.T @ b / len(a)

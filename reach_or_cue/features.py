import numpy as np
import pandas as pd
import scipy.signal

from .config import EPS

# EMG envelope.
F_EMG_HIGHPASS = 20.0       # Hz
F_EMG_ENVELOPE = 5.0        # Hz
EMG_LAGS       = (0.0, 0.1) # s

# Movement-related cortical potential.
F_MRCP        = (0.05, 5.0)               # Hz
MRCP_LAGS     = (0.0, 0.1, 0.2, 0.3, 0.4) # s
MRCP_CHANNELS = ('FC1', 'FC2', 'C3', 'Cz', 'C4', 'CP1', 'CP2')

# Event-related desynchronization.
F_ERD        = {'mu': (8.0, 12.0), 'beta': (13.0, 30.0)} # Hz
F_ERD_SMOOTH = 2.0                                       # Hz
ERD_CHANNELS = ('C3', 'Cz', 'C4')

# EEG channel sets: MRCP channels, ERD channels.
EEG_REGIONS = {'central':   (MRCP_CHANNELS, ERD_CHANNELS),
               'central3':  (('C3', 'Cz', 'C4'), ('C3', 'Cz', 'C4')),
               'occipital': (('O1', 'Oz', 'O2'), ('O1', 'Oz', 'O2')),
               'frontal':   (('Fp1', 'Fp2'), ('Fp1', 'Fp2'))}

# Causal sampling: last sample at or before t.
SAMPLE_TOL = 1e-6 # samples, float slack


def emg_envelope(emg, fs):
    sos_hp = scipy.signal.butter(4, F_EMG_HIGHPASS, btype='highpass', fs=fs, output='sos')
    sos_lp = scipy.signal.butter(2, F_EMG_ENVELOPE, btype='lowpass', fs=fs, output='sos')
    return np.clip(causal_filter(sos_lp, np.abs(causal_filter(sos_hp, emg))), EPS, None)


def eeg_mrcp(eeg, fs, names, channels=MRCP_CHANNELS, band=F_MRCP):
    eeg_car = eeg - eeg.mean(axis=1, keepdims=True)
    sos = scipy.signal.butter(2, band, btype='bandpass', fs=fs, output='sos')
    idx = channel_index(names, channels)
    return causal_filter(sos, eeg_car[:, idx]), [names[i] for i in idx], eeg_car


def eeg_band_power(eeg_car, fs, names, channels=ERD_CHANNELS):
    idx = channel_index(names, channels)
    sos_smooth = scipy.signal.butter(2, F_ERD_SMOOTH, btype='lowpass', fs=fs, output='sos')
    powers, cols = [], []
    for band, (lo, hi) in F_ERD.items():
        sos_band = scipy.signal.butter(4, (lo, hi), btype='bandpass', fs=fs, output='sos')
        x_band = causal_filter(sos_band, eeg_car[:, idx])
        powers.append(np.log(np.clip(causal_filter(sos_smooth, x_band ** 2), EPS, None)))
        cols += [f'eeg_{band}_{names[i]}' for i in idx]
    return np.hstack(powers), cols


def series_features(series, t_dec, region='central'):
    eeg, emg = series['eeg'], series['emg']
    mrcp_ch, erd_ch = EEG_REGIONS[region]
    mrcp, mrcp_names, eeg_car = eeg_mrcp(eeg['sig'], eeg['fs'], eeg['names'], mrcp_ch)
    power, power_cols = eeg_band_power(eeg_car, eeg['fs'], eeg['names'], erd_ch)
    env_log = np.log(emg_envelope(emg['sig'], emg['fs']))

    # MRCP amplitude at lags.
    blocks, cols = [], []
    for lag in MRCP_LAGS:
        blocks.append(sample_at(mrcp, eeg['fs'], t_dec - lag))
        cols += [f'eeg_mrcp_{n}_lag{int(lag * 1000)}' for n in mrcp_names]

    # ERD band power.
    blocks.append(sample_at(power, eeg['fs'], t_dec))
    cols += power_cols

    # EMG envelope at lags.
    for lag in EMG_LAGS:
        blocks.append(sample_at(env_log, emg['fs'], t_dec - lag))
        cols += [f'emg_{n}_lag{int(lag * 1000)}' for n in emg['names']]
    return pd.DataFrame(np.hstack(blocks), columns=cols)


def eeg_features(eeg, t_dec, region='central', band=F_MRCP, causal=False):
    mrcp_ch, erd_ch = EEG_REGIONS[region]
    mrcp, mrcp_names, eeg_car = eeg_mrcp(eeg['sig'], eeg['fs'], eeg['names'], mrcp_ch, band)
    power, power_cols = eeg_band_power(eeg_car, eeg['fs'], eeg['names'], erd_ch)

    # MRCP amplitude at lags, then ERD band power.
    blocks, cols = [], []
    for lag in MRCP_LAGS:
        blocks.append(sample_at(mrcp, eeg['fs'], t_dec - lag, causal))
        cols += [f'eeg_mrcp_{n}_lag{int(lag * 1000)}' for n in mrcp_names]
    blocks.append(sample_at(power, eeg['fs'], t_dec, causal))
    cols += power_cols
    return pd.DataFrame(np.hstack(blocks), columns=cols)


def emg_features(emg, t, causal=False):
    env_log = np.log(emg_envelope(emg['sig'], emg['fs']))

    # EMG envelope at lags.
    blocks, cols = [], []
    for lag in EMG_LAGS:
        blocks.append(sample_at(env_log, emg['fs'], t - lag, causal))
        cols += [f'emg_{n}_lag{int(lag * 1000)}' for n in emg['names']]
    return pd.DataFrame(np.hstack(blocks), columns=cols)


def sample_at(x, fs, t, causal=False):
    # Nearest sample, or the last sample at or before t.
    if causal:
        idx = np.clip(np.floor(t * fs + SAMPLE_TOL).astype(int), 0, len(x) - 1)
    else:
        idx = np.clip(np.round(t * fs).astype(int), 0, len(x) - 1)
    return x[idx]


def causal_filter(sos, x):
    zi = scipy.signal.sosfilt_zi(sos)[:, :, None] * x[0][None, None, :]
    y, _ = scipy.signal.sosfilt(sos, x, axis=0, zi=zi)
    return y


def channel_index(names, wanted):
    lookup  = {n.lower(): i for i, n in enumerate(names)}
    missing = [w for w in wanted if w.lower() not in lookup]
    if missing:
        print(f'    missing channels: {missing}')
    return [lookup[w.lower()] for w in wanted if w.lower() in lookup]

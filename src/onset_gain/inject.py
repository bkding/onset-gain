import mne
import numpy as np
from scipy.optimize import brentq

# Synthetic readiness potential.
RAMP_PRE  = 1.0 # s, linear fall to -A before onset
RAMP_POST = 0.2 # s, linear return after onset
CENTER    = 'Cz'
HALF_AT   = ('C3', 'C4') # mean weight 0.5 here
MONTAGE   = 'standard_1005'


def template_weights(names):
    # Gaussian of the great-circle distance to Cz on the unit sphere.
    pos  = mne.channels.make_standard_montage(MONTAGE).get_positions()['ch_pos']
    pos  = {k.lower(): np.asarray(v, float) for k, v in pos.items()}
    unit = lambda n: pos[n.lower()] / np.linalg.norm(pos[n.lower()])
    c    = unit(CENTER)
    dist = lambda n: float(np.arccos(np.clip(unit(n) @ c, -1, 1)))
    d_half = np.array([dist(n) for n in HALF_AT])
    sigma  = brentq(lambda s: np.mean(np.exp(-d_half ** 2 / (2 * s ** 2))) - 0.5, 1e-3, 10.0)
    d = np.array([dist(n) if n.lower() in pos else np.nan for n in names])
    w = np.exp(-d ** 2 / (2 * sigma ** 2))
    return np.nan_to_num(w), d, sigma


def waveform(n, fs, onsets, amp):
    t = np.arange(n) / fs
    s = np.zeros(n)
    for T in onsets:
        pre  = (t >= T - RAMP_PRE) & (t < T)
        post = (t >= T) & (t < T + RAMP_POST)
        s[pre]  += -amp * (t[pre] - (T - RAMP_PRE)) / RAMP_PRE
        s[post] += -amp * (1 - (t[post] - T) / RAMP_POST)
    return s


def centered_weights(names):
    # Average-reference template scaled to 1 at Cz, so Cz carries exactly A after referencing.
    w, _, _ = template_weights(names)
    k = [n.lower() for n in names].index(CENTER.lower())
    return (w - w.mean()) / (w[k] - w.mean())


def inject_onsets(eeg, onsets, amp):
    w = centered_weights(eeg['names'])
    s = waveform(len(eeg['sig']), eeg['fs'], onsets, amp)
    return {**eeg, 'sig': eeg['sig'] + s[:, None] * w[None, :]}

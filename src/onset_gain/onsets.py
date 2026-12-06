import re

import numpy as np
import scipy.signal

# Wrist speed, as in WEEG_FindEvents.m.
WRIST     = '4'
SG_WIN    = 31
SG_ORDER  = 3

# Original HandStart rule.
ORIG_THR    = 5.0 # cm/s
ORIG_BEFORE = 200 # samples before first digit touch

# Audit rule.
V_MIN   = 1.0 # cm/s, WAY paper threshold
BASE    = 0.5 # s before LED
BASE_SD = 3.0

# Botzer and Karniel 2009 rule.
BK_SEGMENT = 0.15 # s, static and movement segments
BK_FRAC    = 0.2  # of peak speed, end of the search

# Extrapolation rule, after Oostwoud Wijdenes et al. 2014.
EXTRAP_FRAC = (0.25, 0.75) # of peak speed, points of the line

# EMG onset on epochs around LED on.
EPOCH   = (-1.0, 9.0) # s
FS_EP   = 100.0       # Hz
EMG_SD  = 5.0         # baseline SDs of log envelope
SUSTAIN = 0.05        # s above threshold to count as onset

# Accelerometer jerk: rate of change of the low-passed acceleration.
F_ACC  = 10.0 # Hz, zero-phase low-pass, offline labels only
SMOOTH = 0.05 # s, centred moving average


def wrist_position(kin):
    cols = {}
    for i, n in enumerate(kin['names']):
        m = re.match(r'P([xyz])(\d+)\b', n)
        if m and m.group(2) == WRIST:
            cols[m.group(1)] = i
    return kin['sig'][:, [cols['x'], cols['y'], cols['z']]]


def wrist_speed(kin):
    pos = wrist_position(kin)
    d   = np.vstack([np.zeros((1, 3)), np.diff(pos, axis=0)])
    vel = scipy.signal.savgol_filter(d, SG_WIN, SG_ORDER, axis=0) * kin['fs']
    return np.linalg.norm(vel, axis=1)


def original_onset(speed, i_touch):
    # Index of the start of the nearest supra-threshold run before touch - 200 samples.
    p   = i_touch - ORIG_BEFORE
    rev = speed[p::-1]
    q   = np.flatnonzero(rev > ORIG_THR)
    if len(q) == 0:
        return None
    gap = np.flatnonzero(np.diff(q) > 1)
    if len(gap):
        q = q[:gap[0] + 1]
    return p - q[-1]


def onset_audit(speed, fs, i_led, i_touch):
    base = speed[max(i_led - int(round(BASE * fs)), 0):i_led]
    thr  = max(V_MIN, base.mean() + BASE_SD * base.std())
    out  = {'threshold': thr, 'base_mean': base.mean(), 'base_sd': base.std(),
            'anchor': np.nan, 'onset': np.nan, 'reason': ''}
    if i_touch <= i_led:
        out['reason'] = 'touch before LED'
        return out
    anchor = i_led + int(np.argmax(speed[i_led:i_touch + 1]))
    out['anchor'] = anchor / fs
    if speed[anchor] <= thr:
        out['reason'] = 'not at rest before LED'
        return out

    # Backward from the anchor to the first sample below threshold.
    below = np.flatnonzero(speed[i_led:anchor + 1] < thr)
    if len(below) == 0:
        out['reason'] = 'moving at LED'
        return out
    out['onset'] = (i_led + below[-1] + 1) / fs
    return out


def onset_bk(pos, speed, fs, i_led, i_anchor):
    m   = int(round(BK_SEGMENT * fs))
    out = {'onset_bk': np.nan, 'bk_end': np.nan, 'bk_cost': np.nan, 'bk_reason': ''}
    below = np.flatnonzero(speed[i_led:i_anchor + 1] < BK_FRAC * speed[i_anchor])
    if len(below) == 0 or i_led < m:
        out['bk_reason'] = 'above 20% of peak at LED'
        return out
    i_end = i_led + below[-1] + 1
    out['bk_end'] = i_end / fs

    # Displacement along the rest-to-peak direction.
    rest = pos[i_led - m:i_led].mean(axis=0)
    u    = pos[i_anchor] - rest
    x    = (pos - rest) @ (u / np.linalg.norm(u))

    # Static mean before each candidate onset, one-parameter cubic after it.
    q    = np.arange(i_led, i_end + 1)
    tau3 = (np.arange(m) / fs) ** 3
    win  = np.lib.stride_tricks.sliding_window_view(x, m)
    stat = win[q - m]
    x0   = stat.mean(axis=1, keepdims=True)
    move = win[q] - x0
    jerk = move @ tau3 / (tau3 @ tau3)
    cost = (np.sqrt(((stat - x0) ** 2).mean(axis=1))
            + np.sqrt(((move - jerk[:, None] * tau3) ** 2).mean(axis=1)))

    # Latest local minimum of the summed RMS errors; global minimum kept for comparison.
    loc = np.flatnonzero((cost[1:-1] < cost[:-2]) & (cost[1:-1] <= cost[2:])) + 1
    k   = int(loc[-1]) if len(loc) else int(np.argmin(cost))
    out['onset_bk']        = q[k] / fs
    out['bk_cost']         = cost[k]
    out['bk_n_minima']     = len(loc)
    out['onset_bk_global'] = q[int(np.argmin(cost))] / fs
    return out


def onset_extrapolated(speed, fs, i_led, i_anchor):
    seg = speed[i_led:i_anchor + 1]
    lo, hi = (np.flatnonzero(seg < f * speed[i_anchor]) for f in EXTRAP_FRAC)
    if len(lo) == 0 or len(hi) == 0:
        return np.nan
    i_lo, i_hi = i_led + lo[-1] + 1, i_led + hi[-1] + 1
    if i_hi <= i_lo:
        return np.nan

    # Line through the two crossings, extended to zero speed.
    slope = (speed[i_hi] - speed[i_lo]) / ((i_hi - i_lo) / fs)
    return i_lo / fs - speed[i_lo] / slope


def emg_onset(t, above):
    n = int(round(SUSTAIN * FS_EP))
    run = np.convolve(above.astype(int), np.ones(n, int), mode='valid') == n
    idx = np.flatnonzero(run & (t[:len(run)] >= 0))
    return float(t[idx[0]]) if len(idx) else np.nan


def lowpass_acc(acc, fs):
    return scipy.signal.sosfiltfilt(scipy.signal.butter(4, F_ACC, fs=fs, output='sos'), acc,
                                    axis=0)


def jerk(a, fs):
    # Jerk magnitude of the low-passed acceleration, centred moving average.
    j = np.r_[0.0, np.linalg.norm(np.diff(a, axis=0), axis=1)] * fs
    k = int(round(SMOOTH * fs))
    return np.convolve(j, np.ones(k) / k, mode='same')

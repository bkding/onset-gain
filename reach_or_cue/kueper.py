import re
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from .config import PRE_ONSET, STEP, STOP_GUARD

# Recording.
REF_CHANNEL  = 'FCz'
ACC_CHANNELS = ('x_dir', 'y_dir', 'z_dir')

# Markers.
START, END       = 8, 9
RELEASE, PUSH    = 22, 23
MOCAP, ERROR     = 100, 3
EXTRA            = 27
MOCAP_PAIR       = 1.0  # s, S100 within this of S22
ERROR_AFTER      = 0.5  # s, S3 this soon after S22 marks an error trial
MOVE_MAX         = 10.0 # s, S23 after S22 within this

# Rest after Kirchner 2014.
WARMUP      = 10.0 # s
REST_BEFORE = 1.0  # s, excluded before onset
REST_AFTER  = 2.0  # s, excluded after the switch push
NO_PUSH     = 4.0  # s, movement end when no push was found
EXTRA_SPAN  = (-1.0, 2.0) # s, around S27


def load_set(root, file):
    raw = mne.io.read_raw_brainvision(Path(root) / file, preload=True, verbose='error')
    raw.set_channel_types({c: 'misc' for c in ACC_CHANNELS}, verbose='error')
    mne.add_reference_channels(raw, REF_CHANNEL, copy=False)
    raw.set_eeg_reference('average', projection=False, verbose='error')
    fs  = raw.info['sfreq']
    eeg = raw.get_data(picks='eeg').T * 1e6
    acc = raw.get_data(picks=list(ACC_CHANNELS)).T
    names = [raw.ch_names[i] for i in mne.pick_types(raw.info, eeg=True)]
    mk = []
    for a in raw.annotations:
        m = re.search(r'S\s*(\d+)$', a['description'])
        if m:
            mk.append({'code': int(m.group(1)), 'time': float(a['onset'])})
    return {'eeg': {'sig': eeg, 'fs': fs, 'names': names}, 'acc': {'sig': acc, 'fs': fs},
            'markers': pd.DataFrame(mk).sort_values('time').reset_index(drop=True),
            'duration': len(eeg) / fs}


def movements(mk, onset='s22'):
    t22, t23 = _times(mk, RELEASE), _times(mk, PUSH)
    t100, t3 = _times(mk, MOCAP), _times(mk, ERROR)
    rows = []
    for t in t22:
        near = t100[np.abs(t100 - t) <= MOCAP_PAIR]
        push = t23[(t23 > t) & (t23 <= t + MOVE_MAX)]
        prev = t23[t23 < t]
        rows.append({'s22': t, 's100': near[np.argmin(np.abs(near - t))] if len(near) else np.nan,
                     'push': push[0] if len(push) else np.nan,
                     'prev_push': prev[-1] if len(prev) else np.nan,
                     'error': bool(((t3 >= t) & (t3 <= t + ERROR_AFTER)).any())})
    mv = pd.DataFrame(rows)
    mv['onset'] = mv[onset]
    mv['valid'] = ~mv['error'] & mv['onset'].notna()
    mv['since_push'] = mv['onset'] - mv['prev_push']
    return mv


def session_span(mk, duration):
    start = _times(mk, START)
    end   = _times(mk, END)
    lo = max(WARMUP, start[0] if len(start) else 0.0)
    hi = end[-1] if len(end) and end[-1] > lo else duration
    return lo, min(hi, duration - STEP)


def motion_masks(mv, mk, before=REST_BEFORE, after=REST_AFTER):
    start = mv['onset'].fillna(mv['s22'])
    start = np.fmin(start, mv['s22'])
    stop  = mv['push'].fillna(mv['s22'] + NO_PUSH)
    lo = list(start - before)
    hi = list(stop + after)
    for t in _times(mk, EXTRA):
        lo.append(t + EXTRA_SPAN[0])
        hi.append(t + EXTRA_SPAN[1])
    return _merge(np.array(lo), np.array(hi))


def label_times(duration, mv, mk):
    t0, t1 = session_span(mk, duration)
    t      = np.arange(t0, t1, STEP)
    label  = np.full(len(t), -1)
    for onset in mv.loc[mv['valid'], 'onset']:
        label[(t >= onset - PRE_ONSET) & (t < onset)] = 1

    # Rest outside movement masks, dropping inter-trial gaps that end in an error.
    lo, hi = motion_masks(mv, mk)
    free   = ~_inside(t, lo, hi)
    gap_lo = np.r_[t0, hi]
    for ts in _times(mk, ERROR):
        k = np.flatnonzero(gap_lo <= ts)
        if len(k):
            a = gap_lo[k[-1]]
            b = lo[np.searchsorted(lo, a, side='right')] if np.any(lo > a) else t1
            free &= ~((t >= a) & (t < b))
    label[free & (label == -1)] = 0
    return t, label


def since_push(t, mk):
    push = _times(mk, PUSH)
    k    = np.searchsorted(push, t, side='right') - 1
    t0   = session_span(mk, np.inf)[0]
    return np.where(k >= 0, t - push[np.clip(k, 0, None)], t - t0)


def prep_windows(mv, mk, t, pre, post):
    lo, hi = motion_masks(mv, mk, before=pre, after=STOP_GUARD)
    hs     = np.sort(mv.loc[mv['valid'], 'onset'].to_numpy())
    return {'m_lo': lo, 'm_hi': hi, 'hs': hs, 'w_lo': hs - pre, 'w_hi': hs + post,
            'free_min': (~_inside(t, lo, hi)).sum() * STEP / 60}


def _times(mk, code):
    return np.sort(mk.loc[mk['code'] == code, 'time'].to_numpy())


def _merge(lo, hi):
    order = np.argsort(lo)
    m_lo, m_hi = [], []
    for a, b in zip(lo[order], hi[order]):
        if m_lo and a <= m_hi[-1]:
            m_hi[-1] = max(m_hi[-1], b)
        else:
            m_lo.append(a)
            m_hi.append(b)
    return np.array(m_lo), np.array(m_hi)


def _inside(x, lo, hi):
    if len(lo) == 0 or len(x) == 0:
        return np.zeros(len(x), bool)
    j = np.searchsorted(lo, x, side='right') - 1
    return (j >= 0) & (x < hi[np.clip(j, 0, None)])

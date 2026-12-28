import re
import tempfile
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import scipy.signal

from .config import MIN_RT, PRE_ONSET, STEP
from .features import F_MRCP, MRCP_LAGS, causal_filter, sample_at
from .intervals import inside, merge

# Recording.
FS           = 250.0 # Hz, common rate
REF_CHANNEL  = 'Cz'
EOG_CHANNELS = ('EOGU', 'EOGD', 'EOGL', 'EOGR')
EOG_PAIRS    = {'heog': ('EOGL', 'EOGR'), 'veog': ('EOGU', 'EOGD')}
ACC_CHANNELS = ('X', 'Y', 'Z')
MISC         = ('TRIG',) + ACC_CHANNELS
F_ANTIALIAS  = 100.0 # Hz, causal low-pass before decimation
TASK         = 'reachingandgrasping'

# Rest windows.
WARMUP        = 10.0 # s, filter warm-up at run start
PRE_CUE_REST  = 1.0  # s, pre rest before the start tone
POST_CUE_GAP  = 0.5  # s, post rest starts after the start tone
POST_ONSET    = 1.5  # s, post rest ends before onset
MASK_BEFORE   = 1.0  # s, masked before onset in all rest
RETURN_GUARD  = 0.5  # s, around the cup return
NO_RETURN_END = 1.0  # s, before the next tone when no return was found

# Cue-locked control.
CUE_ONSET = 1.0 # s, indicator length after the start tone


def run_stem(root, sub, ses, run):
    return Path(root) / f'sub-{sub:02d}' / f'ses-{ses:02d}' / 'eeg' / \
        f'sub-{sub:02d}_ses-{ses:02d}_task-{TASK}_run-{run:04d}'


def load_run(root, sub, ses, run):
    with tempfile.TemporaryDirectory() as tmp:
        raw = mne.io.read_raw_brainvision(_header(run_stem(root, sub, ses, run), tmp),
                                          preload=True, verbose='error')
    raw.set_channel_types({**{c: 'eog' for c in EOG_CHANNELS}, **{c: 'misc' for c in MISC}},
                          verbose='error')

    # Reference channel back in, then average reference over EEG.
    mne.add_reference_channels(raw, REF_CHANNEL, copy=False)
    raw.set_eeg_reference('average', projection=False, verbose='error')
    fs  = raw.info['sfreq']
    eeg = raw.get_data(picks='eeg').T * 1e6
    eog = raw.get_data(picks=list(EOG_CHANNELS)).T * 1e6
    acc = raw.get_data(picks=list(ACC_CHANNELS)).T * 1e6
    names = [raw.ch_names[i] for i in mne.pick_types(raw.info, eeg=True)]

    # Causal anti-alias filter and decimation to the common rate.
    if fs != FS:
        step = int(round(fs / FS))
        sos  = scipy.signal.butter(8, F_ANTIALIAS, btype='lowpass', fs=fs, output='sos')
        eeg, eog, acc = (causal_filter(sos, x)[::step] for x in (eeg, eog, acc))
    eog = dict(zip(EOG_CHANNELS, eog.T))
    return {'eeg': {'sig': eeg, 'fs': FS, 'names': names},
            'eog': {'sig': np.column_stack([eog[a] - eog[b] for a, b in EOG_PAIRS.values()]),
                    'fs': FS, 'names': list(EOG_PAIRS)},
            'acc': {'sig': acc, 'fs': FS, 'names': list(ACC_CHANNELS)},
            'duration': len(eeg) / FS}


def load_events(table, sub, ses, mat_run):
    t  = table[(table['sub'] == sub) & (table['ses'] == ses) & (table['Run'] == mat_run)]
    t  = t[t['TrialStartIndex'].notna() & t['TrialEndIndex'].notna()]
    fs = float(t['fs'].iloc[0])
    ev = pd.DataFrame({'trial':    t['TrialNumber'].astype(int).to_numpy(),
                       'tone':     (t['TrialStartIndex'].to_numpy() - 1) / fs,
                       'end':      (t['TrialEndIndex'].to_numpy() - 1) / fs,
                       'onset':    (t['AccStartIndex'].to_numpy() - 1) / fs,
                       'discard':  t['TrialDiscardIndex'].to_numpy() == 1,
                       'manual':   t['AccDetectionFlag'].to_numpy() == 1,
                       'target':   t['TgtID'].to_numpy()})
    return _validity(ev).sort_values('tone').reset_index(drop=True)


def read_events(events_dir, sub, labels='dataset', test=False):
    ev = pd.read_csv(Path(events_dir) / f'events_sub{sub:02d}.csv')
    if test:
        ev = pd.concat([ev, pd.read_csv(Path(events_dir) / f'events_test_sub{sub:02d}.csv')
                        .assign(test=True)], ignore_index=True)
    if labels == 'audit':
        return audit_labels(ev)
    if labels == 'common':
        return common_labels(ev)
    return ev


def audit_labels(ev):
    # Audit onsets as labels; trials without an audit are excluded like discarded ones.
    ev = ev.copy()
    ev['onset'] = ev['audit_onset']
    return _validity(ev)


def common_labels(ev):
    # Dataset onsets as labels, on the trials valid under both the dataset and the audit onsets.
    ev = ev.copy()
    ev['valid'] = ev['valid'].astype(bool) & audit_labels(ev)['valid']
    return ev


def motion_masks(ev, before=MASK_BEFORE, returns=True):
    # Movement masks: before onset to the end tone, and the cup return.
    start = np.where(ev['valid'], ev['onset'], np.fmin(ev['tone'], ev['onset']))
    lo, hi = list(start - before), list(ev['end'])
    nxt = np.r_[ev['tone'].to_numpy()[1:], np.inf]
    for e, n in zip(ev.itertuples(), nxt):
        if not returns:
            break
        if e.ret_found:
            lo.append(e.ret_start - RETURN_GUARD)
            hi.append(e.ret_end + RETURN_GUARD)
        else:
            lo.append(e.end)
            hi.append(n - NO_RETURN_END)
    return merge(np.array(lo), np.array(hi))


def label_times(duration, ev, rest_mode, keep=None):
    t     = np.arange(WARMUP, duration - STEP, STEP)
    label = np.full(len(t), -1)
    use   = ev['valid'] if keep is None else ev['valid'] & keep
    for onset in ev.loc[use, 'onset']:
        label[(t >= onset - PRE_ONSET) & (t < onset)] = 1
    lo, hi = motion_masks(ev)
    free   = ~inside(t, lo, hi)
    if rest_mode == 'all':
        label[free & (label == -1)] = 0
        return t, label
    for e in ev[use].itertuples():
        if rest_mode == 'pre':
            a, b = e.tone - PRE_CUE_REST, min(e.tone, e.onset - PRE_ONSET)
        else:
            a, b = e.tone + POST_CUE_GAP, e.onset - POST_ONSET
        if b > a:
            label[(t >= a) & (t < b) & free & (label == -1)] = 0
    return t, label


def prep_windows(ev, t, pre, post, keep=None, returns=True):
    use    = ev['valid'] if keep is None else ev['valid'] & keep
    lo, hi = motion_masks(ev, before=pre, returns=returns)
    hs     = np.sort(ev.loc[use, 'onset'].to_numpy())
    return {'m_lo': lo, 'm_hi': hi, 'hs': hs, 'w_lo': hs - pre, 'w_hi': hs + post,
            'free_min': (~inside(t, lo, hi)).sum() * STEP / 60}


def cue_state(t, ev):
    on = ev[['tone', 'end']].to_numpy()
    return ((t[:, None] >= on[:, 0]) & (t[:, None] < on[:, 1])).any(axis=1)


def eog_features(eog, t, causal=False):
    sos = scipy.signal.butter(2, F_MRCP, btype='bandpass', fs=eog['fs'], output='sos')
    x   = causal_filter(sos, eog['sig'])
    blocks, cols = [], []
    for lag in MRCP_LAGS:
        blocks.append(sample_at(x, eog['fs'], t - lag, causal))
        cols += [f'eog_{n}_lag{int(lag * 1000)}' for n in eog['names']]
    return pd.DataFrame(np.hstack(blocks), columns=cols)


def _validity(ev):
    ev['rt']          = ev['onset'] - ev['tone']
    ev['false_start'] = ~ev['discard'] & (ev['rt'] < MIN_RT)
    ev['valid']       = ~ev['discard'] & ~ev['false_start'] & ev['onset'].notna()
    return ev


def _header(stem, tmp):
    # Header copy pointing at the BIDS data and marker files when it names other files.
    vhdr = Path(f'{stem}_eeg.vhdr')
    text = vhdr.read_text(encoding='latin-1')
    data, mark = Path(f'{stem}_eeg.eeg'), Path(f'{stem}_eeg.vmrk')
    if f'DataFile={data.name}' in text:
        return str(vhdr)
    text = re.sub(r'^DataFile=.*$', lambda _: f'DataFile={data.resolve()}', text, flags=re.M)
    text = re.sub(r'^MarkerFile=.*$', lambda _: f'MarkerFile={mark.resolve()}', text,
                  flags=re.M)
    out = Path(tmp) / vhdr.name
    out.write_text(text, encoding='latin-1')
    return str(out)

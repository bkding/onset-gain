from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from . import kueper, thapa
from .cli import causal
from .config import BLOCK_GAP, MIN_RT, N_BLOCKS, STEP
from .features import emg_features
from .online import sign_flip_p
from .timing import time_since, time_since_on
from .way import label_times as way_label_times
from .way import load_led_off, load_lifts, load_series, select_test_runs

# Lead slots.
U_PRE  = (-1.0, -0.75, -0.5, -0.3, -0.2, -0.1, 0.0) # s
U_POST = (0.15, 0.3, 0.5, 1.0)                      # s
U_ALL  = U_PRE + U_POST
SLOT   = 0.1 # s, slot width

# Detection-window label: [T - DET_SLOT, T) against earlier waiting.
DET_SLOT = 0.5 # s

# Label keys: name -> (lead, width).
LABELS    = {**{f'{u:+.2f}': (u, SLOT) for u in U_ALL}, 'det': (0.0, DET_SLOT)}
PRE_KEYS  = tuple(f'{u:+.2f}' for u in U_PRE)
POST_KEYS = tuple(f'{u:+.2f}' for u in U_POST)

# Risk set.
AFTER = 0.5 # s, excluded after movement end
GUARD = 1.1 # s, unused before an onset without a usable label
EDGE  = 1.0 # s, excluded at the recording end
TOL   = 1e-9

# Second stage.
C_STAGE2 = 1e4

# Group statistics.
N_BOOT = 2000
SEED   = 0


def risk_segments(t, moves, t_end, extra=(), drop_at=()):
    # Waiting segments between merged exclusion zones; each segment ends at the next zone.
    lo = np.r_[moves['start'], [a for a, _ in extra]].astype(float)
    hi = np.r_[moves['hi'], [b for _, b in extra]].astype(float)
    owner = np.r_[np.arange(len(moves['start'])), -np.ones(len(extra), int)]
    order = np.argsort(lo, kind='stable')
    m_lo, m_hi, m_own = [], [], []
    for a, b, k in zip(lo[order], hi[order], owner[order]):
        if m_lo and a <= m_hi[-1]:
            m_hi[-1] = max(m_hi[-1], b)
        else:
            m_lo.append(a)
            m_hi.append(b)
            m_own.append(k)
    m_lo, m_hi, m_own = np.array(m_lo), np.array(m_hi), np.array(m_own, int)

    # Segment of each grid point; -1 inside zones or at the recording end.
    k   = np.searchsorted(m_lo, t, side='right')
    ins = (k > 0) & (t < m_hi[np.clip(k - 1, 0, None)]) if len(m_lo) else np.zeros(len(t), bool)
    seg = np.where(ins | (t > t_end - EDGE), -1, k)

    # Segment status: ends at a valid onset, censored, or dropped.
    n_seg  = len(m_lo) + 1
    status = np.full(n_seg, 'censor', dtype=object)
    s_end  = np.r_[m_lo, t_end - EDGE]
    onset  = np.full(n_seg, np.nan)
    for j, own in enumerate(m_own):
        if own >= 0 and moves['valid'][own]:
            status[j], onset[j] = 'valid', moves['onset'][own]
        if own >= 0 and moves['drop'][own]:
            status[j] = 'drop'
    for ts in drop_at:
        kk = np.searchsorted(m_lo, ts, side='right')
        inside = kk > 0 and ts < m_hi[kk - 1]
        status[kk - 1 if inside else kk] = 'drop'
    return {'seg': seg, 'status': status, 'end': s_end, 'onset': onset,
            'm_lo': m_lo, 'm_hi': m_hi}


def slot_labels(t, moves, rs, u, slot=SLOT):
    # Labels for lead u: 1 slot, 0 earlier waiting, -1 unused; and the onsets with a slot.
    label  = np.full(len(t), -1, np.int8)
    seg    = rs['seg']
    m      = int(round(u / STEP))
    width  = int(round(slot / STEP))
    hits   = []

    # Censored segments: negative except the last GUARD seconds.
    for j in np.flatnonzero(rs['status'] == 'censor'):
        label[(seg == j) & (t < rs['end'][j] - GUARD)] = 0

    if u <= 0:
        for j in np.flatnonzero(rs['status'] == 'valid'):
            idx = np.flatnonzero(seg == j)
            if len(idx) == 0:
                continue
            i_t = np.searchsorted(t, rs['onset'][j] - TOL, side='left')
            a, b = i_t + m - width, i_t + m
            if a >= idx[0] and b - 1 <= idx[-1]:
                label[idx[idx < a]] = 0
                label[a:b] = 1
                hits.append(rs['onset'][j])
        return label, np.array(hits)

    # Retrospective slots inside each valid movement's own zone; negatives are all waiting.
    for j in np.flatnonzero(rs['status'] == 'valid'):
        label[seg == j] = 0
    for k in np.flatnonzero(moves['valid'] & ~moves['drop']):
        T   = moves['onset'][k]
        i_t = np.searchsorted(t, T - TOL, side='left')
        a, b = i_t + m - width, i_t + m
        if a >= 0 and b <= len(t) and t[a] >= T - TOL and t[b - 1] < moves['hi'][k]:
            label[a:b] = 1
            hits.append(T)
    return label, np.array(hits)


def stage2_fit(Z, y, c=C_STAGE2, clip=None):
    # Unweighted logistic regression on standardized inputs, nearly unpenalized by default.
    mu, sd = Z.mean(axis=0), np.clip(Z.std(axis=0), 1e-12, None)
    m = LogisticRegression(C=c, max_iter=5000, tol=1e-10)
    m.fit((Z - mu) / sd, y)

    # Training range of the flagged columns, for clipping at scoring.
    if clip is None or not np.any(clip):
        return m, mu, sd
    cols = np.flatnonzero(clip)
    return m, mu, sd, (cols, Z[:, cols].min(axis=0), Z[:, cols].max(axis=0))


def stage2_logp(fit, Z):
    m, mu, sd = fit[:3]
    if len(fit) > 3:
        Z = stage2_clip(fit, Z)
    d = m.decision_function((Z - mu) / sd)
    return -np.logaddexp(0, -d), -np.logaddexp(0, d), d


def stage2_clip(fit, Z):
    cols, lo, hi = fit[3]
    Z = np.array(Z, dtype=float)
    Z[:, cols] = np.clip(Z[:, cols], lo, hi)
    return Z


def clip_counts(fit, Z):
    # Per clipped column on finite rows: (column, n, below range, above range, lo, hi).
    if len(fit) < 4:
        return []
    cols, lo, hi = fit[3]
    Z = np.asarray(Z, dtype=float)
    Z = Z[np.isfinite(Z).all(axis=1)]
    return [(int(j), len(Z), int((Z[:, j] < a).sum()), int((Z[:, j] > b).sum()), float(a), float(b))
            for j, a, b in zip(cols, lo, hi)]


def log_lik(y, logp1, logp0):
    return float(np.sum(np.where(y == 1, logp1, logp0)))


def base_log_lik(y_train, y_held):
    p = np.clip(y_train.mean(), 1e-12, 1 - 1e-12)
    return float(np.sum(np.where(y_held == 1, np.log(p), np.log(1 - p))))


def auc_or_nan(y, s):
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


def boot_ci(x, n=N_BOOT, seed=SEED):
    x   = np.asarray(x, float)
    x   = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    m   = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def holm(p):
    p     = np.asarray(p, float)
    out   = np.full(len(p), np.nan)
    ok    = np.flatnonzero(np.isfinite(p))
    order = ok[np.argsort(p[ok])]
    run   = 0.0
    for rank, i in enumerate(order):
        run    = max(run, min(1.0, (len(ok) - rank) * p[i]))
        out[i] = run
    return out


def flip_p(d, n=200000, seed=0):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return np.nan
    if len(d) <= 16:
        return sign_flip_p(d)
    rng   = np.random.default_rng(seed)
    signs = rng.choice((-1, 1), size=(n, len(d)))
    return float(np.mean(np.abs((signs * d).mean(axis=1)) >= abs(d.mean()) - 1e-12))


def block_ids(t):
    # Four equal blocks over the full grid of a run; points near inner edges are gaps.
    edges = np.linspace(t.min(), t.max() + 1e-9, N_BLOCKS + 1)
    block = np.clip(np.searchsorted(edges, t, side='right') - 1, 0, N_BLOCKS - 1)
    gap   = np.min(np.abs(t[:, None] - edges[None, 1:-1]), axis=1) < BLOCK_GAP / 2
    return block, gap


def load_way(args, pid):
    pdir      = Path(args.data_root) / f'P{pid}'
    events    = load_lifts(pdir, pid, args.labels or 'audit')
    test_runs = select_test_runs(load_lifts(pdir, pid))
    leds      = load_led_off(pdir, pid)
    units = {}
    for run in sorted(int(r) for r in events['run'].unique() if r not in test_runs):
        series   = load_series(pdir, pid, run)
        duration = min(len(series['eeg']['sig']) / series['eeg']['fs'],
                       len(series['emg']['sig']) / series['emg']['fs'])
        ev  = events[events['run'] == run].sort_values('led_on').reset_index(drop=True)
        led = leds[leds['run'] == run]
        t, _ = way_label_times(duration, ev, 'all')
        tf_led, state = time_since_on(t, led['led_on'], led['led_off'])
        timef = pd.DataFrame({'tf_led_on': state, 'tf_led': tf_led,
                              'tf_ledoff': time_since(t, led['led_off'], 0.0)})
        start = ev['hand_start']
        if 'hand_start_dataset' in ev:
            start = start.fillna(np.minimum(ev['led_on'], ev['hand_start_dataset']))
        valid = (ev['hand_start'].notna() & (ev['rt'] >= MIN_RT)).to_numpy()
        moves = {'start': start.to_numpy(), 'onset': ev['hand_start'].to_numpy(),
                 'hi': (ev['hand_stop'] + AFTER).to_numpy(), 'valid': valid,
                 'drop': np.zeros(len(ev), bool)}
        units[run] = {'t': t, 'time': timef, 'eeg': series['eeg'], 'moves': moves,
                      'rs': risk_segments(t, moves, duration),
                      'emg': emg_features(series['emg'], t, causal(args)), 'eog': None,
                      't_onsets': moves['onset'][valid]}
    return units


def load_thapa(args, pid):
    ev_all = pd.read_csv(Path(args.events) / f'events_sub{pid:02d}.csv')
    if args.labels == 'audit':
        ev_all = thapa.audit_labels(ev_all)
    units = {}
    for (ses, run), ev in ev_all.groupby(['ses', 'run']):
        ev = ev.sort_values('tone').reset_index(drop=True)
        d  = thapa.load_run(Path(args.data_root), pid, ses, run)
        t, _ = thapa.label_times(d['duration'], ev, 'all')
        tf_tone, state = time_since_on(t, ev['tone'], ev['end'])
        timef = pd.DataFrame({'tf_cue': state, 'tf_tone': tf_tone,
                              'tf_end': time_since(t, ev['end'], 0.0)})
        valid = ev['valid'].to_numpy(bool)
        start = np.where(valid, ev['onset'], np.fmin(ev['tone'], ev['onset']))
        nxt   = np.r_[ev['tone'].to_numpy()[1:], np.inf]
        found = ev['ret_found'].astype(bool).to_numpy()
        hi    = np.where(found, np.fmax(ev['end'], ev['ret_end'] + AFTER),
                         np.fmax(ev['end'], nxt - thapa.NO_RETURN_END))
        moves = {'start': start, 'onset': ev['onset'].to_numpy(), 'hi': hi, 'valid': valid,
                 'drop': np.zeros(len(ev), bool)}
        units[int(run)] = {'t': t, 'time': timef, 'eeg': d['eeg'], 'moves': moves,
                           'rs': risk_segments(t, moves, d['duration']), 'emg': None,
                           'eog': thapa.eog_features(d['eog'], t, causal(args)),
                           't_onsets': moves['onset'][valid]}
    return units


def load_kueper(args, pid):
    split = pd.read_csv(args.events)
    dev   = split[(split['participant'] == pid) & (split['split'] == 'dev')]
    units = {}
    for r in dev.itertuples():
        d  = kueper.load_set(Path(args.data_root), r.file)
        mk = d['markers']
        mv = kueper.movements(mk, 's22')
        t, _ = kueper.label_times(d['duration'], mv, mk)
        timef = pd.DataFrame({'tf_push': kueper.since_push(t, mk)})
        start = np.fmin(mv['onset'].fillna(mv['s22']), mv['s22']).to_numpy()
        stop  = mv['push'].fillna(mv['s22'] + kueper.NO_PUSH).to_numpy()
        valid = mv['valid'].to_numpy(bool)
        moves = {'start': start, 'onset': mv['onset'].to_numpy(), 'hi': stop + AFTER,
                 'valid': valid, 'drop': mv['error'].to_numpy(bool)}
        extra = [(x + kueper.EXTRA_SPAN[0], x + kueper.EXTRA_SPAN[1])
                 for x in kueper._times(mk, kueper.EXTRA)]
        rs = risk_segments(t, moves, d['duration'], extra, kueper._times(mk, kueper.ERROR))
        units[int(r.set)] = {'t': t, 'time': timef, 'eeg': d['eeg'], 'moves': moves, 'rs': rs,
                             'emg': None, 'eog': None, 't_onsets': moves['onset'][valid]}
    return units


# Loaders: one unit per dev run with grid, time features, raw EEG, movements and risk segments.
LOADERS = {'way': load_way, 'thapa': load_thapa, 'kueper': load_kueper}

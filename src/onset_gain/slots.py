import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from .config import STEP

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
    return {'seg': seg, 'status': status, 'end': s_end, 'onset': onset}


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


def check_finite(df, cols, what):
    # Stops on a non-finite log-likelihood or count: sums skip a NaN and the group statistics drop
    # an infinite gain, so the fold would vanish from the estimate.
    bad = df[~np.isfinite(df[cols].to_numpy(float)).all(axis=1)]
    if len(bad):
        raise SystemExit(f'{what}: {len(bad)} folds with non-finite {", ".join(cols)}, first '
                         f'{bad.iloc[0][["pid", "key", "held", *cols]].to_dict()}')


def by_pid(df, by=()):
    # Rows by the given columns, then participant, numeric IDs as numbers: the participant order of
    # the second-stage gain tables, which fixes the bootstrap and sign-flip draws.
    def key(c):
        if c.name != 'pid':
            return c
        s = c.astype(str)
        return s.astype(int) if s.str.fullmatch(r'\d+').all() else s
    return df.sort_values([*by, 'pid'], key=key)

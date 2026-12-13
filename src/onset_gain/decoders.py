import numpy as np
import scipy.signal
from sklearn.metrics import roc_auc_score

from .config import BLOCK_GAP, N_BLOCKS, N_THREADS
from .evaluation import C_GRID, block_ids, make_model
from .features import causal_filter

# Decoders: upper band edge, target rate, window samples, anti-alias cutoff.
DECODERS = {'xdawn':  {'name': 'xDAWN', 'hi': 5.0, 'fs': 25.0, 'n': 25, 'aa': 10.0},
            'eegnet': {'name': 'EEGNet', 'hi': 40.0, 'fs': 125.0, 'n': 125, 'aa': 50.0}}
BP_ORDER = 2
AA_ORDER = 8

# xDAWN and tangent space.
N_FILTER  = 4
ESTIMATOR = 'oas'

# EEGNet-8,2 (Lawhern 2018) and training.
F1, D, F2   = 8, 2, 16
KERNEL      = 64  # samples, about half a second at 125 Hz
DROPOUT     = 0.5
LR          = 1e-3
BATCH       = 64
MAX_EPOCHS  = 100
PATIENCE    = 10
NEG_RATIO   = 10   # negatives per positive in each epoch
VAL_SHARE   = 0.15 # last share of a single training run used for early stopping
VAL_GAP     = 2.0  # s, dropped before the validation part
SEED        = 0
INFER_BATCH = 4096

# Inner networks: chronological groups of training runs.
INNER_GROUPS = 3

# One training run per fold (Kueper): inner groups and strict training scores from its time blocks.
TIME_BLOCKS = ('kueper',)


def decoder_input(eeg, low, cfg, car):
    # Causal band-pass and anti-alias filter at the native rate, common average first if car.
    fs     = eeg['fs']
    sos_bp = scipy.signal.butter(BP_ORDER, (low, cfg['hi']), btype='bandpass', fs=fs,
                                 output='sos')
    sos_aa = scipy.signal.butter(AA_ORDER, cfg['aa'], btype='lowpass', fs=fs, output='sos')
    x = eeg['sig'] - eeg['sig'].mean(axis=1, keepdims=True) if car else eeg['sig']
    return causal_filter(sos_aa, causal_filter(sos_bp, x)).astype(np.float32)


def unmix(x, cleaner):
    # Cleaning matrix on the filtered EEG; ICA cleaners only.
    assert not np.any(cleaner['B']), 'decoders take ICA cleaners, not EOG regression'
    return x @ cleaner['A'].astype(np.float32).T


def decimation(fs, cfg):
    step = int(round(fs / cfg['fs']))
    assert abs(fs / step - cfg['fs']) < 1e-9, f'{fs} Hz is not an integer multiple'
    return step


def window_ends(t, fs):
    # Last native sample at or before each grid point.
    return np.floor(t * fs + 1e-9).astype(int)


def fit_xdawn(sig, ends, y, units, train, held, step, cfg, strict):
    def build_xy(parts):
        X = np.concatenate([_windows(sig[r], ends[r][i], step, cfg['n']) for r, i in parts])
        return X.astype(np.float64), np.concatenate([y[r][i] for r, i in parts]).astype(int)

    # Inner groups for C: training runs, or time blocks of the single run.
    if len(train) >= 2:
        groups = [[(r, i)] for r, i in _labeled(y, train)]
    else:
        r    = train[0]
        keep = np.flatnonzero(y[r] >= 0)
        block, near = block_ids(units[r]['t'][keep])
        groups = [[(r, keep[(block == b) & ~near])] for b in range(N_BLOCKS)]
    feats = []
    for g in range(len(groups)):
        fit_parts = [p for h, grp in enumerate(groups) if h != g for p in grp]
        Xf, yf = build_xy(fit_parts)
        Xv, yv = build_xy(groups[g])
        if yf.sum() == 0 or yv.sum() == 0 or yv.sum() == len(yv):
            continue
        ts = _riemann().fit(Xf, yf)
        feats.append((ts.transform(Xf), yf, ts.transform(Xv), yv))
    from joblib import Parallel, delayed
    one  = lambda c, Ff, yf, Fv, yv: roc_auc_score(yv, make_model(c).fit(Ff, yf)
                                                       .decision_function(Fv))
    aucs = Parallel(n_jobs=N_THREADS, prefer='threads')(delayed(one)(c, *f) for c in C_GRID
                                                        for f in feats)
    scores = [np.mean(aucs[i * len(feats):(i + 1) * len(feats)]) if feats else np.nan
              for i in range(len(C_GRID))]
    c = C_GRID[int(np.nanargmax(scores))] if np.isfinite(scores).any() else 1.0

    Xt, yt = build_xy(_labeled(y, train))
    ts = _riemann().fit(Xt, yt)
    lr = make_model(c).fit(ts.transform(Xt), yt)
    s_held = _score_xdawn(ts, lr, sig[held], ends[held], step, cfg['n'])
    s_blk = {}
    if strict:
        s_blk = _strict_xdawn(sig, ends, y, units, train, step, cfg, c, build_xy)
    return s_held, s_blk, {'c': c, 'inner_auc': float(np.nanmax(scores))}


def fit_eegnet(sig, ends, y, units, train, held, step, cfg, strict):
    import torch
    dev = torch.device('cuda')

    # One tensor per fold: runs concatenated, standardized with training-run statistics.
    stats = np.concatenate([sig[r][ends[r][0]:ends[r][-1] + 1] for r in train])
    big, gi = _stacked(sig, ends, *_moments(stats), dev)

    # Training and validation points: last training run, or the last part of a single run.
    if len(train) >= 2:
        tr_parts = _labeled(y, train[:-1])
        va_parts = _labeled(y, train[-1:])
    else:
        tr_parts, va_parts = _split_last(y, units, train[0], None)
    model, info = _train_eegnet(big, gi, y, tr_parts, va_parts, step, cfg, dev)
    s_held = _infer(model, big, gi[held], step, cfg['n'])

    s_blk = {}
    if strict:
        assert len(train) == 1, 'strict EEGNet scores with several training runs need --inner'
        j = train[0]
        block, gap = block_ids(units[j]['t'])
        s = np.full(len(block), np.nan)
        for b in range(N_BLOCKS):
            tr_b, va_b = _split_last(y, units, j, (block != b) & ~gap)
            if sum((y[r][i] == 1).sum() for r, i in tr_b) == 0:
                continue
            m_b, _ = _train_eegnet(big, gi, y, tr_b, va_b, step, cfg, dev)
            s[block == b] = _infer(m_b, big, gi[j][block == b], step, cfg['n'])
        s_blk[j] = s
    info['gpu_mb'] = round(torch.cuda.max_memory_allocated() / 1e6)
    del big
    torch.cuda.empty_cache()
    return s_held, s_blk, info


def fit_eegnet_inner(sig, ends, y, units, train, held, step, cfg, strict):
    # Inner networks only: out-of-sample scores per group, their mean logit on the held-out run.
    import torch
    dev = torch.device('cuda')
    groups, extra = _inner_groups(y, units, train, time_blocks=strict)
    extra = {key.replace('{held}', str(held)): v for key, v in extra.items()}
    held_logits, s_blk, rows = [], {}, []
    for g, (score, fit) in enumerate(groups):
        parts = [(r, np.flatnonzero(fit[r] & (y[r] >= 0))) for r in sorted(fit)]
        parts = [(r, i) for r, i in parts if len(i)]
        if sum((y[r][i] == 1).sum() for r, i in parts) == 0:
            rows.append({'group': g, 'skipped': True})
            continue
        tr, va = _inner_split(parts, units)
        stats = np.concatenate([sig[r][ends[r][a]:ends[r][b] + 1]
                                for r in sorted(fit) for a, b in _segments(fit[r])])
        big, gi = _stacked(sig, ends, *_moments(stats), dev)
        model, info = _train_eegnet(big, gi, y, tr, va, step, cfg, dev)
        held_logits.append(_infer(model, big, gi[held], step, cfg['n']))
        for r in sorted(score):
            idx = np.flatnonzero(score[r])
            s_blk.setdefault(r, np.full(len(ends[r]), np.nan))[idx] = _infer(model, big, gi[r][idx],
                                                                             step, cfg['n'])
        rows.append({'group': g, 'skipped': False, **info})
        del big, model
        torch.cuda.empty_cache()
    s_held = np.mean(held_logits, axis=0) if held_logits else np.full(len(ends[held]), np.nan)
    for g, h in enumerate(held_logits):
        extra[f'inner|EEGNet|{{k}}|{held}|{g}'] = h.astype(np.float32)
    info = {'n_inner': len(held_logits),
            'epochs': ';'.join(str(r.get('epochs', '')) for r in rows),
            'best_epoch': ';'.join(str(r.get('best_epoch', '')) for r in rows),
            'val_loss': ';'.join(f'{r["val_loss"]:.4f}' if 'val_loss' in r else '' for r in rows),
            'n_pos_train': ';'.join(str(r.get('n_pos_train', '')) for r in rows),
            'groups': ';'.join('+'.join(str(x) for x in sorted(s)) for s, _ in groups),
            'gpu_mb': round(torch.cuda.max_memory_allocated() / 1e6)}
    return s_held, s_blk, info, extra


def _moments(stats):
    return stats.mean(axis=0), stats.std(axis=0) + 1e-6


def _stacked(sig, ends, mean, sd, dev):
    # Runs standardized and concatenated on the device; window ends on the joint index.
    import torch
    runs = sorted(sig)
    big  = torch.from_numpy(np.concatenate([(sig[r] - mean) / sd for r in runs])
                            .astype(np.float32)).to(dev)
    gi, o = {}, 0
    for r in runs:
        gi[r] = ends[r] + o
        o += len(sig[r])
    return big, gi


def _windows(x, ends, step, n):
    idx = ends[:, None] - step * np.arange(n - 1, -1, -1)[None, :]
    return np.transpose(x[idx], (0, 2, 1))


def _labeled(y, runs, mask=None):
    out = []
    for r in runs:
        keep = y[r] >= 0
        if mask is not None and r in mask:
            keep = keep & mask[r]
        out.append((r, np.flatnonzero(keep)))
    return out


def _riemann():
    from pyriemann.estimation import XdawnCovariances
    from pyriemann.tangentspace import TangentSpace
    from sklearn.pipeline import make_pipeline

    class BatchXdawnCovariances(XdawnCovariances):
        # Same estimator; the per-window OAS loop replaced by a batched one (equal to 1e-16).
        def transform(self, X):
            X  = self.Xd_.transform(X)
            PX = np.concatenate([np.broadcast_to(self.P_, (len(X),) + self.P_.shape), X], axis=1)
            return _oas_batch(PX)

    return make_pipeline(BatchXdawnCovariances(nfilter=N_FILTER, estimator=ESTIMATOR),
                         TangentSpace(metric='riemann'))


def _oas_batch(X):
    # sklearn.covariance.oas for each window: centered, biased empirical covariance, OAS shrinkage.
    n, p  = X.shape[-1], X.shape[-2]
    Xc    = X - X.mean(axis=-1, keepdims=True)
    S     = Xc @ np.swapaxes(Xc, -1, -2) / n
    alpha = (S ** 2).mean(axis=(-2, -1))
    mu    = np.trace(S, axis1=-2, axis2=-1) / p
    den   = (n + 1) * (alpha - mu ** 2 / p)
    s     = np.where(den == 0, 1.0, np.minimum((alpha + mu ** 2) / np.where(den == 0, 1, den), 1.0))
    out   = (1 - s)[:, None, None] * S
    out[:, np.arange(p), np.arange(p)] += (s * mu)[:, None]
    return out


def _score_xdawn(ts, lr, x, ends, step, n):
    out = np.empty(len(ends))
    for a in range(0, len(ends), INFER_BATCH):
        W = _windows(x, ends[a:a + INFER_BATCH], step, n).astype(np.float64)
        out[a:a + INFER_BATCH] = lr.decision_function(ts.transform(W))
    return out


def _strict_xdawn(sig, ends, y, units, train, step, cfg, c, build_xy):
    out = {}
    if len(train) >= 2:
        for j in train:
            rest = [r for r in train if r != j]
            Xt, yt = build_xy(_labeled(y, rest))
            ts = _riemann().fit(Xt, yt)
            lr = make_model(c).fit(ts.transform(Xt), yt)
            out[j] = _score_xdawn(ts, lr, sig[j], ends[j], step, cfg['n'])
        return out
    j = train[0]
    block, gap = block_ids(units[j]['t'])
    s = np.full(len(block), np.nan)
    for b in range(N_BLOCKS):
        Xt, yt = build_xy(_labeled(y, [j], {j: (block != b) & ~gap}))
        if yt.sum() == 0:
            continue
        ts = _riemann().fit(Xt, yt)
        lr = make_model(c).fit(ts.transform(Xt), yt)
        s[block == b] = _score_xdawn(ts, lr, sig[j], ends[j][block == b], step, cfg['n'])
    out[j] = s
    return out


def _inner_groups(y, units, train, time_blocks=False):
    # Four time blocks of the single training run (Kueper), as in the information gain.
    if time_blocks and len(train) == 1:
        j = train[0]
        block, gap = block_ids(units[j]['t'])
        groups = [({j: block == b}, {j: (block != b) & ~gap}) for b in range(N_BLOCKS)]
        return groups, {f'gap|{{held}}|{j}': gap}

    # Three chronological run groups, or two runs in turn with the earlier one fitted first; a
    # single run in three time blocks with gaps.
    if len(train) >= 2:
        chunks = [[int(x) for x in c] for c in
                  np.array_split(np.array(sorted(train)), min(len(train), INNER_GROUPS))]
        if len(train) == 2:
            chunks.reverse()
        groups = []
        for c in chunks:
            score = {r: np.ones(len(y[r]), bool) for r in c}
            fit   = {r: np.ones(len(y[r]), bool) for r in train if r not in c}
            groups.append((score, fit))
        return groups, {}
    n_blocks = INNER_GROUPS
    tglob, off = {}, 0.0
    for r in sorted(train):
        t = units[r]['t']
        tglob[r] = t - t[0] + off
        off = tglob[r][-1] + 1.0
    allt  = np.concatenate([tglob[r] for r in sorted(train)])
    edges = np.linspace(allt.min(), allt.max() + 1e-9, n_blocks + 1)
    block = {r: np.clip(np.searchsorted(edges, tglob[r], side='right') - 1, 0, n_blocks - 1)
             for r in train}
    gap   = {r: np.min(np.abs(tglob[r][:, None] - edges[None, 1:-1]), axis=1) < BLOCK_GAP / 2
             for r in train}
    groups = []
    for b in range(n_blocks):
        score = {r: block[r] == b for r in train if (block[r] == b).any()}
        fit   = {r: (block[r] != b) & ~gap[r] for r in train if ((block[r] != b) & ~gap[r]).any()}
        groups.append((score, fit))
    return groups, {f'gap|{{held}}|{r}': gap[r] for r in train}


def _inner_split(parts, units):
    # Validation: the last run of the fitting data, or the last share of a single run.
    if len(parts) >= 2:
        return parts[:-1], parts[-1:]
    r, idx = parts[0]
    t   = units[r]['t'][idx]
    cut = t.min() + (1 - VAL_SHARE) * (t.max() - t.min())
    return [(r, idx[t < cut - VAL_GAP])], [(r, idx[t >= cut])]


def _segments(mask):
    # Contiguous runs of True as (first, last) indices.
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def _split_last(y, units, r, mask):
    # Last VAL_SHARE of the labeled time for validation, with VAL_GAP dropped before it.
    keep = y[r] >= 0
    if mask is not None:
        keep &= mask
    idx = np.flatnonzero(keep)
    t   = units[r]['t'][idx]
    cut = t.min() + (1 - VAL_SHARE) * (t.max() - t.min())
    return [(r, idx[t < cut - VAL_GAP])], [(r, idx[t >= cut])]


def _train_eegnet(big, gi, y, tr_parts, va_parts, step, cfg, dev):
    import torch
    from braindecode.models import EEGNet
    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    rng = np.random.default_rng(SEED)

    g_tr = np.concatenate([gi[r][i] for r, i in tr_parts])
    y_tr = np.concatenate([y[r][i] for r, i in tr_parts]).astype(int)
    g_va = np.concatenate([gi[r][i] for r, i in va_parts])
    y_va = np.concatenate([y[r][i] for r, i in va_parts]).astype(int)
    pos, neg = np.flatnonzero(y_tr == 1), np.flatnonzero(y_tr == 0)
    model = EEGNet(n_chans=big.shape[1], n_outputs=2, n_times=cfg['n'], F1=F1, D=D, F2=F2,
                   kernel_length=KERNEL, drop_prob=DROPOUT).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    ar  = torch.arange(cfg['n'] - 1, -1, -1, device=dev) * step
    gt_tr = torch.as_tensor(g_tr, device=dev)
    yt_tr = torch.as_tensor(y_tr, device=dev)
    va_w = _balanced(y_va)
    best, best_state, wait, curve = np.inf, None, 0, []
    for epoch in range(MAX_EPOCHS):
        n_neg = min(len(neg), NEG_RATIO * len(pos))
        pick  = np.r_[pos, rng.choice(neg, n_neg, replace=False)]
        pick  = pick[rng.permutation(len(pick))]
        w     = _balanced(y_tr[pick])
        lossf = torch.nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=dev))
        model.train()
        pk = torch.as_tensor(pick, device=dev)
        tr_loss = torch.zeros((), device=dev)
        for a in range(0, len(pick), BATCH):
            b   = pk[a:a + BATCH]
            xb  = big[gt_tr[b][:, None] - ar[None, :]].permute(0, 2, 1)
            opt.zero_grad()
            loss = lossf(model(xb), yt_tr[b])
            loss.backward()
            opt.step()
            tr_loss += loss.detach() * len(b)
        tr_loss = float(tr_loss)
        va_loss = _val_loss(model, big, g_va, y_va, va_w, ar, dev) if y_va.sum() else np.nan
        curve.append((epoch, tr_loss / len(pick), va_loss))
        if va_loss < best - 1e-6:
            best, wait = va_loss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    best_epoch = int(np.nanargmin([c[2] for c in curve])) if np.isfinite(best) else len(curve) - 1
    return model, {'epochs': len(curve), 'best_epoch': best_epoch,
                   'train_loss': curve[best_epoch][1], 'val_loss': curve[best_epoch][2],
                   'n_pos_train': int(len(pos)), 'n_val': int(len(y_va))}


def _balanced(y):
    n1 = max(int(y.sum()), 1)
    n0 = max(int(len(y) - y.sum()), 1)
    return np.array([len(y) / (2 * n0), len(y) / (2 * n1)])


def _gather(big, g, ar):
    import torch
    idx = torch.as_tensor(g, device=big.device)[:, None] - ar[None, :]
    return big[idx].permute(0, 2, 1).contiguous()


def _val_loss(model, big, g, y, w, ar, dev):
    import torch
    model.eval()
    lossf = torch.nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=dev),
                                      reduction='sum')
    tot, norm = 0.0, 0.0
    with torch.no_grad():
        for a in range(0, len(g), INFER_BATCH):
            yb  = torch.from_numpy(y[a:a + INFER_BATCH]).to(dev)
            tot += lossf(model(_gather(big, g[a:a + INFER_BATCH], ar)), yb).item()
            norm += float(w[y[a:a + INFER_BATCH]].sum())
    return tot / norm


def _infer(model, big, g, step, n):
    import torch
    model.eval()
    ar  = torch.arange(n - 1, -1, -1, device=big.device) * step
    out = np.empty(len(g))
    with torch.no_grad():
        for a in range(0, len(g), INFER_BATCH):
            z = model(_gather(big, g[a:a + INFER_BATCH], ar))
            out[a:a + INFER_BATCH] = (z[:, 1] - z[:, 0]).cpu().numpy()
    return out

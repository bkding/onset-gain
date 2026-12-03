import numpy as np


def merge(lo, hi):
    # Union of intervals [lo, hi), sorted by start.
    order = np.argsort(lo)
    m_lo, m_hi = [], []
    for a, b in zip(lo[order], hi[order]):
        if m_lo and a <= m_hi[-1]:
            m_hi[-1] = max(m_hi[-1], b)
        else:
            m_lo.append(a)
            m_hi.append(b)
    return np.array(m_lo), np.array(m_hi)


def inside(x, lo, hi):
    # Points inside sorted, disjoint intervals [lo, hi).
    if len(lo) == 0 or len(x) == 0:
        return np.zeros(len(x), bool)
    j = np.searchsorted(lo, x, side='right') - 1
    return (j >= 0) & (x < hi[np.clip(j, 0, None)])

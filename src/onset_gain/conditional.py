import numpy as np
from sklearn.linear_model import LogisticRegression

from .slots import log_lik

# Penalty grid of the signal coefficients; the timing slope keeps the unit penalty of C = 1.
C_SIGNAL = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
MAX_ITER = 5000
TOL      = 1e-10


def conditional_fit(X, y, V, c):
    # Timing logit in column 0, signal features after, standardized on the fitted rows.
    mu = X.mean(axis=0)
    sd = np.clip(X.std(axis=0), 1e-12, None)
    Z  = (X - mu) / sd
    W  = (V - mu) / sd

    # Signal columns scaled by sqrt(c): a fit at C = 1 then penalizes |gamma|^2 / (2 c).
    Z[:, 1:] *= np.sqrt(c)
    m = LogisticRegression(C=1.0, max_iter=MAX_ITER, tol=TOL)
    m.fit(Z, y)
    a, b  = m.intercept_[0], m.coef_[0, 0]
    gamma = m.coef_[0, 1:] * np.sqrt(c)

    # Signal contribution clipped to its range on the fitted rows; timing logit never clipped.
    fitted = Z[:, 1:] @ m.coef_[0, 1:]
    lo, hi = fitted.min(), fitted.max()
    g = W[:, 1:] @ gamma
    d = a + b * W[:, 0] + np.clip(g, lo, hi)
    return d, {'c': c, 'lo': lo, 'hi': hi, 'n_low': int((g < lo).sum()),
               'n_high': int((g > hi).sum()), 'iterations': int(m.n_iter_[0]),
               'converged': bool(m.n_iter_[0] < MAX_ITER)}


def conditional_select(X, y, group, V):
    # Each inner group left out in turn; pooled mean log loss, ties to the smaller c.
    loss = np.zeros(len(C_SIGNAL))
    for grp in np.unique(group):
        val = group == grp
        for i, c in enumerate(C_SIGNAL):
            d, _ = conditional_fit(X[~val], y[~val], X[val], c)
            nll = -logit_log_lik(y[val], d)
            loss[i] += nll
    loss /= len(y)
    i = int(loss.argmin())

    # Refit on all training rows at the chosen c.
    d, info = conditional_fit(X, y, V, C_SIGNAL[i])
    return d, {**info, 'loss': loss[i]}, loss


def logit_log_lik(y, d):
    return log_lik(y, -np.logaddexp(0, -d), -np.logaddexp(0, d))

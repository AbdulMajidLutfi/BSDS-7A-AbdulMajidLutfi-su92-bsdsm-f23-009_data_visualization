"""Week 9 model and metric implementations written with NumPy.

Every public function below is a hand-written procedure.  It contains no
scikit-learn, statsmodels, or scipy implementation.
"""
from __future__ import annotations

import numpy as np


def ols_inv(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fit an OLS model with (X.T X)^-1 X.T y; assumes a nonsingular matrix."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    return np.linalg.inv(X.T @ X) @ X.T @ y


def ols_solve(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fit OLS by solving X.T X beta = X.T y without an inverse."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    return np.linalg.solve(X.T @ X, X.T @ y)


def ols_cholesky(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fit OLS after Cholesky factoring X.T X, using two triangular solves."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    gram = X.T @ X
    right = X.T @ y
    L = np.linalg.cholesky(gram)
    z = np.linalg.solve(L, right)
    return np.linalg.solve(L.T, z)


def ols_qr(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fit OLS by QR decomposition, solving R beta = Q.T y."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    Q, R = np.linalg.qr(X, mode="reduced")
    return np.linalg.solve(R, Q.T @ y)


def ols_svd(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fit OLS with the Moore-Penrose pseudo-inverse from a thin SVD."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    tol = np.finfo(float).eps * max(X.shape) * s[0]
    inverse = np.zeros_like(s)
    inverse[s > tol] = 1.0 / s[s > tol]
    return Vt.T @ (inverse * (U.T @ y))


def linear_gd(X: np.ndarray, y: np.ndarray, eta: float,
              max_iter: int = 20000, tol: float = 1e-10,
              beta0: np.ndarray | None = None) -> tuple[np.ndarray, list[float], int, str]:
    """Minimize J(beta)=||y-X beta||^2/(2n) with batch gradient descent."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    n = len(y)
    beta = np.zeros(X.shape[1]) if beta0 is None else np.asarray(beta0, float).copy()
    history = []
    status = "stalled"
    for it in range(max_iter):
        residual = y - X @ beta
        cost = float((residual @ residual) / (2.0 * n))
        history.append(cost)
        if not np.isfinite(cost) or np.max(np.abs(beta)) > 1e100:
            return beta, history, it + 1, "diverged"
        grad = -(X.T @ residual) / n
        if np.max(np.abs(grad)) < tol:
            status = "converged"
            break
        beta_new = beta - eta * grad
        if not np.all(np.isfinite(beta_new)):
            return beta_new, history + [float("inf")], it + 1, "diverged"
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new
            status = "converged"
            break
        beta = beta_new
    else:
        residual = y - X @ beta
        history.append(float((residual @ residual) / (2.0 * n)))
    return beta, history, len(history), status


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    z = np.asarray(z, float)
    out = np.empty_like(z)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    ez = np.exp(z[~positive])
    out[~positive] = ez / (1.0 + ez)
    return out


def logistic_loss(X: np.ndarray, y: np.ndarray, beta: np.ndarray) -> float:
    """Calculate mean binary cross-entropy log-loss."""
    X, y, beta = np.asarray(X, float), np.asarray(y, float), np.asarray(beta, float)
    z = X @ beta
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def logistic_gd(X: np.ndarray, y: np.ndarray, eta: float,
                max_iter: int = 30000, tol: float = 1e-8,
                beta0: np.ndarray | None = None) -> tuple[np.ndarray, list[float], int, str]:
    """Minimize logistic log-loss with batch gradient descent."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    n = len(y)
    beta = np.zeros(X.shape[1]) if beta0 is None else np.asarray(beta0, float).copy()
    history = []
    status = "stalled"
    for it in range(max_iter):
        p = sigmoid(X @ beta)
        loss = logistic_loss(X, y, beta)
        history.append(loss)
        grad = X.T @ (p - y) / n
        if np.max(np.abs(grad)) < tol:
            status = "converged"
            break
        beta_new = beta - eta * grad
        if not np.all(np.isfinite(beta_new)):
            return beta_new, history, it + 1, "diverged"
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new
            status = "converged"
            break
        beta = beta_new
    return beta, history, len(history), status


def irls_logistic(X: np.ndarray, y: np.ndarray, max_iter: int = 100,
                  tol: float = 1e-10) -> tuple[np.ndarray, list[float], int]:
    """Fit binary logistic regression by Newton/IRLS using solves, no inverse."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    beta = np.zeros(X.shape[1])
    history = [logistic_loss(X, y, beta)]
    for it in range(max_iter):
        p = sigmoid(X @ beta)
        W = np.clip(p * (1.0 - p), 1e-12, None)
        Hessian = X.T @ (W[:, None] * X)
        gradient = X.T @ (y - p)
        try:
            step = np.linalg.solve(Hessian, gradient)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(Hessian, gradient, rcond=None)[0]
        beta_new = beta + step
        loss = logistic_loss(X, y, beta_new)
        history.append(loss)
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new
            return beta, history, it + 1
        beta = beta_new
    return beta, history, max_iter


def r2(y: np.ndarray, yhat: np.ndarray) -> float:
    """Return 1 - SSE/SST, undefined if SST is zero."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    sse = np.sum((y - yhat) ** 2)
    sst = np.sum((y - y.mean()) ** 2)
    return float(1.0 - sse / sst) if sst != 0 else float("nan")


def adj_r2(y: np.ndarray, yhat: np.ndarray, p: int) -> float:
    """Return adjusted R-squared for p fitted coefficients including intercept."""
    n = len(np.asarray(y))
    base = r2(y, yhat)
    return float(1.0 - (1.0 - base) * (n - 1) / (n - p))


def rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    """Return square root of mean squared residual."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def mae(y: np.ndarray, yhat: np.ndarray) -> float:
    """Return mean absolute residual."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.mean(np.abs(y - yhat)))


def mape(y: np.ndarray, yhat: np.ndarray) -> float:
    """Return mean absolute percentage error, excluding zero actual values."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    mask = y != 0
    return float(np.mean(np.abs((y[mask] - yhat[mask]) / y[mask])) * 100.0)


def residual_se(y: np.ndarray, yhat: np.ndarray, n_params: int) -> float:
    """Return residual standard error sqrt(SSE/(n-n_params))."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.sqrt(np.sum((y - yhat) ** 2) / (len(y) - n_params)))


def confusion(y: np.ndarray, prob: np.ndarray, threshold: float = 0.5):
    """Return (tp, fn, fp, tn) using actual rows top, predicted columns left/right."""
    y, prob = np.asarray(y, int), np.asarray(prob, float)
    pred = (prob >= threshold).astype(int)
    tp = int(np.sum((y == 1) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    tn = int(np.sum((y == 0) & (pred == 0)))
    return tp, fn, fp, tn


def accuracy(tp: int, fn: int, fp: int, tn: int) -> float:
    """Return fraction of correct predictions."""
    return (tp + tn) / (tp + fn + fp + tn)


def precision(tp: int, fn: int, fp: int, tn: int) -> float:
    """Return TP/(TP+FP), or 0 if no positive prediction exists."""
    return tp / (tp + fp) if tp + fp else 0.0


def recall(tp: int, fn: int, fp: int, tn: int) -> float:
    """Return TP/(TP+FN), or 0 if no positive actual exists."""
    return tp / (tp + fn) if tp + fn else 0.0


def specificity(tp: int, fn: int, fp: int, tn: int) -> float:
    """Return TN/(TN+FP)."""
    return tn / (tn + fp) if tn + fp else 0.0


def f1(tp: int, fn: int, fp: int, tn: int) -> float:
    """Return harmonic mean of precision and recall."""
    pr = precision(tp, fn, fp, tn)
    rc = recall(tp, fn, fp, tn)
    return 2 * pr * rc / (pr + rc) if pr + rc else 0.0


def roc_sweep(y: np.ndarray, prob: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sweep distinct thresholds and return threshold, FPR, and TPR arrays."""
    y, prob = np.asarray(y, int), np.asarray(prob, float)
    thresholds = np.unique(np.r_[0.0, prob])
    thresholds = thresholds[::-1]
    fpr, tpr = [], []
    positives = np.sum(y == 1)
    negatives = np.sum(y == 0)
    for threshold in thresholds:
        pred = (prob >= threshold).astype(int)
        tp = np.sum((y == 1) & (pred == 1))
        fp = np.sum((y == 0) & (pred == 1))
        tpr.append(tp / positives)
        fpr.append(fp / negatives)
    order = np.argsort(fpr)
    return thresholds[order], np.asarray(fpr)[order], np.asarray(tpr)[order]


def auc_trapezoid(fpr: np.ndarray, tpr: np.ndarray) -> float:
    """Integrate an ROC curve using the trapezoid rule."""
    fpr, tpr = np.asarray(fpr, float), np.asarray(tpr, float)
    order = np.argsort(fpr)
    return float(np.trapezoid(tpr[order], fpr[order]))


def auc_pairs(y: np.ndarray, prob: np.ndarray) -> float:
    """Return Mann-Whitney AUC by counting positive-negative pairs."""
    y, prob = np.asarray(y, int), np.asarray(prob, float)
    positive = prob[y == 1]
    negative = prob[y == 0]
    return float(np.mean(positive[:, None] > negative[None, :])
                 + 0.5 * np.mean(positive[:, None] == negative[None, :]))

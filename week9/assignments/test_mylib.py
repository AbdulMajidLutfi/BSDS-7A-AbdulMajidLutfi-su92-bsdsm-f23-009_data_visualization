"""Checkpoint tests for the Week 9 NumPy toolkit."""
import numpy as np
import pandas as pd

import mylib


def test_ols_six():
    df = pd.read_csv("data/ols_six.csv")
    X = np.column_stack([
        np.ones(len(df)),
        df["x1_staff_delta"].to_numpy(float),
        df["x2_shift_delta"].to_numpy(float),
    ])
    y = df["y_throughput"].to_numpy(float)
    beta = mylib.ols_qr(X, y)
    np.testing.assert_allclose(beta, [50, 8, 3], rtol=0, atol=1e-10)


def test_ols_five():
    df = pd.read_csv("data/ols_five.csv")
    X = np.column_stack([np.ones(len(df)), df["hours_studied"].to_numpy(float)])
    y = df["exam_score"].to_numpy(float)
    beta = mylib.ols_qr(X, y)
    yhat = X @ beta
    np.testing.assert_allclose(beta, [20, 10], rtol=0, atol=1e-10)
    assert abs(mylib.r2(y, yhat) - 10 / 11) < 1e-10
    assert abs(mylib.rmse(y, yhat) - np.sqrt(20)) < 1e-10
    assert abs(mylib.mae(y, yhat) - 4) < 1e-10


def test_logit_hand():
    X = np.column_stack([np.ones(4), [1, 2, 3, 4]])
    y = np.array([0, 0, 1, 1], float)
    beta = np.array([0.0, 0.0])
    assert abs(mylib.logistic_loss(X, y, beta) - np.log(2)) < 1e-12

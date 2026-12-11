import numpy as np

def svm_hinge_sgd(X: list, y: list, lr: float, lam: float, n_epochs: int) -> dict:
    """
    Returns fitted parameters and training predictions. Rounding the parameters to 4 decimals is optional.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    weights = np.zeros(shape=X.shape[1])
    bias = float(0)
    for _ in range(n_epochs):
        for xi, yi in zip(X, y):
            margin = yi * (xi @ weights + bias)
            weights -= lr * lam * weights
            if margin < 1:
                weights += lr * yi * xi
                bias += lr * yi

    predictions = np.where((X @ weights + bias) > 0, 1, -1)
    return {"weights": weights, "bias": bias, "predictions": predictions}
        

import numpy as np

def hinge_loss(y_true: list, y_score: list, margin: float = 1.0, reduction: str = "mean") -> float:
    """
    Returns the loss as a float.
    """
    loss = np.maximum(0, margin - np.array(y_true) * np.array(y_score))
    if reduction == "mean":
        return np.mean(loss)
    else:
        return np.sum(loss)
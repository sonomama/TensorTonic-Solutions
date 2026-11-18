import numpy as np

def pca(X: list, n_components: int = 2) -> tuple:
    """
    Returns transformed rows and explained variance ratios.
    """
    n_samples = len(X)
    X = np.array(X)
    X = (X - np.mean(X, axis=0))
    C = 1 / (n_samples - 1) * np.transpose(X) @ X
    evals, evecs = np.linalg.eigh(C)
    top_evals = evals[-n_components:][::-1] / sum(evals)
    top_evecs = evecs[-n_components:][::-1]
    for i in range(top_evecs.shape[0]):
        max_ind = np.argmax(abs(top_evecs[i]))
        top_evecs[i] = top_evecs[i] * (-1 if top_evecs[i, max_ind] < 0 else 1)

    proj = X @ np.transpose(top_evecs)
    
    return proj, top_evals

    

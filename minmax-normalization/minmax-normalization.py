import numpy as np

def minmax_scale(X: list, axis: int = 0, eps: float = 1e-12) -> np.ndarray:
    """
    Returns a floating-point NumPy array matching the shape of X.
    """
    # Write code here
    data_min = np.min(X, axis = axis, keepdims =True)
    data_max = np.max(X, axis = axis, keepdims=True)
    data_range = data_max - data_min

    determinator = np.where(data_range > eps, data_range, 1.0)

    X_norm = (X - data_min) / determinator

    return X_norm
    
    pass
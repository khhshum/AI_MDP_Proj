# Import required dependencies
import numpy as np

def MAE(y_true: np.ndarray, y_pred: np.ndarray) -> np.float64:
    """ Mean Absolute Error: (1/N) * sum(|y_i - y_hat_i|) """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return np.float64(np.mean(np.abs(y_true - y_pred)))

def MSE(y_true: np.ndarray, y_pred: np.ndarray) -> np.float64:
    """ Mean Squared Error: (1/N) * sum((y_i - y_hat_i)^2) """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return np.float64(np.mean((y_true - y_pred) ** 2))

def R2(y_true: np.ndarray, y_pred: np.ndarray) -> np.float64:
    """ Coefficient of determination R^2 = 1 - SS_res / SS_tot. """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0.0:
        # Degenerate case: y_true is constant. R^2 is undefined; report 0 if the
        # prediction is also constant and equal, otherwise a very negative score.
        return np.float64(0.0 if ss_res == 0.0 else -np.inf)
    return np.float64(1.0 - ss_res / ss_tot)

def Corr(y_true: np.ndarray, y_pred: np.ndarray) -> np.float64:
    """ Pearson Correlation Coefficient: Cov(y, y_hat) / (std(y) * std(y_hat)). """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    std_t = np.std(y_true)
    std_p = np.std(y_pred)
    if std_t == 0.0 or std_p == 0.0:
        return np.float64(0.0)
    cov = np.mean((y_true - np.mean(y_true)) * (y_pred - np.mean(y_pred)))
    return np.float64(cov / (std_t * std_p))

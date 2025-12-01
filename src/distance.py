import numpy as np

from dataset import get_dataset


def distance_euclidienne(x: np.ndarray, y: np.ndarray) -> float :
    """
    Calcule de la distance euclidienne entre X et Y.
    """
    return float(np.sqrt(np.sum((x - y) ** 2)))

def distance_manhattan(x, y) -> float:
    """
    Calcule de la distance de manhattan entre X et Y.
    """
    return np.sum(np.abs(x-y))

def distance_chi2(x, y) -> float:
    """
    Calcule de la distance de Chi2 entre X et Y.
    """
    num = (x - y)**2
    den = x + y
    
    mask = den != 0

    return np.sum(num[mask] / den[mask])
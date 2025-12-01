import numpy as np

from dataset import get_dataset


def distance_euclidienne(x: np.ndarray, y: np.ndarray) -> float :
    """
    Pour calculer la distance euclidienne entre deux vecteurs
    """
    return float(np.sqrt(np.sum((x - y) ** 2)))

def distance_manhattan(x, y) :
    """
    Pour calculer la distance de manhattan entre 2 vecteurs
    """
    return np.sum(np.abs(x-y))


def distance_chi2(x, y) :
    """
    Calculer la distance chi2
    """
    num = (x - y)**2
    den = x + y
    
    mask = den != 0

    return np.sum(num[mask] / den[mask])
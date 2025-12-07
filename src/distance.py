"""
distance.py

Fichier contenant différentes fonctions de calcul de distances utilisées pour la classification.

- distance euclidienne
- distance Manhattan
- distance Chi-2 (avec gestion des divisions par zéro)
- distance de Minkowski (paramétrable avec p)
"""
import numpy as np
from .dataset import get_dataset


def distance_euclidienne(x: np.ndarray, y: np.ndarray) -> float :
    """
    Calcul de la distance euclidienne entre X et Y.
    """
    return float(np.sqrt(np.sum((x - y) ** 2)))

def distance_manhattan(x, y) -> float:
    """
    Calcul de la distance de manhattan entre X et Y.
    """
    return float(np.sum(np.abs(x-y)))

def distance_chi2(x, y) -> float:
    """
    Calcul de la distance de Chi2 entre X et Y.
    """
    num = (x - y)**2
    den = x + y
    
    mask = den != 0

    return float(np.sum(num[mask] / den[mask]))

def distance_minkowski(x: np.ndarray, y: np.ndarray, p) -> float:
    """
    Calcul de la distance de Minkowski d'ordre p entre X et Y.
    """
    return float(np.sum(np.abs(x-y) ** p) ** (1.0 / p))
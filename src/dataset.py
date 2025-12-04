"""
dataset.py

Ce fichier contient deux fonctions pour la manipulation des données :
    1. get_dataset : Extrait les données et leurs classes à partir d'un dictionnaire contenant toutes les valeurs extraites du dossier Bdshape.
    2. split_train_test : Sépare les données en ensembles d'entraînement et de test en fonction d'un pourcentage.
"""

import numpy as np
from .lecture import load_data

from typing import Tuple


def get_dataset(data : dict, methode : str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extrait à partir d'un dictionnaire les valeurs et les classes de ces valeurs par rapport à une méthode donnée.
    Args:
        data (dict): Dictionnaire contenant les données organisées par méthodes et classes.
        methode (str): Nom de la méthode pour extraire les données.
    Retourne:
        Tuple[np.ndarray, np.ndarray]: Une matrice(X) contenant les valeurs et un tableau(Y) contenant les classes de chaque valeur.
    """
    X = []      # Matrice qui permet de stocker les valeurs.
    Y = []      # Tableau qui permet de stocker les classes.
    for classe in sorted(data[methode].keys()) : 
        for echantillon in sorted(data[methode][classe]) :
            X.append(data[methode][classe][echantillon])    # Ajout de la valeur dans la matrice.
            Y.append(classe)                                # Ajout de la classe au tableau.
    # Mise au format numpy :
    X = np.array(X)
    Y = np.array(Y)
    return X, Y


def split_train_test(X : np.ndarray, Y : np.ndarray, ratio : float = 0.8) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] :
    """
    Sépare les données en ensembles d'entraînement et de test selon un pourcentage donné.
    Args:
        X (np.ndarray): Les données d'entrée.
        Y (np.ndarray): Les classes correspondantes aux données.
        ratio (float): Pourcentage des données à mettre dans l'ensemble d'entraînement.
    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: 
        - X_train : Données d'entraînement.
        - Y_train : Classes pour l'entraînement.
        - X_test : Données de test.
        - Y_test : Classes pour le test.
    """
    indices = np.arange(len(Y))     # Permets de récupérer les indices.
    np.random.shuffle(indices)      # Mélange les indices.
    X_melange = X[indices]      # Mélange la matrice.
    Y_melange = Y[indices]      # Mélange le tableau comme la matrice.

    taille_train = int(len(Y)*ratio)    # Calcule du nombre de valeur dans la partie train.

    # Construction de la partie entrainement :
    X_train = X_melange[:taille_train]
    Y_train = Y_melange[:taille_train]

    # Construction de la partie test :
    X_test = X_melange[taille_train:]
    Y_test = Y_melange[taille_train:]

    return X_train, Y_train, X_test, Y_test

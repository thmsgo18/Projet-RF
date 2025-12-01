import numpy as np
import random
from typing import Callable, Tuple, List

def knn_distance_all(matrix_train : np.ndarray, x_test : np.ndarray, distance : Callable[[np.ndarray, np.ndarray], float]) -> np.ndarray :
    distances = []
    for x in matrix_train :
        d = distance(x, x_test)
        distances.append(d)
    return np.ndarray(distances)

def knn_kpp(X_train : np.ndarray, Y_train : np.ndarray, vect : np.ndarray, nbr_voisins : int, distance : Callable[[np.ndarray, np.ndarray], float]) -> np.ndarray :
    distances = knn_distance_all(X_train, vect, distance)
    indices_tries = np.argsort(distances)
    knn_indices = indices_tries[:nbr_voisins]
    return Y_train[knn_indices]


def knn_predict_un_vect(X_train : np.ndarray, Y_train : np.ndarray, vect : np.ndarray, nbr_voisins : int, distance : Callable[[np.ndarray, np.ndarray], float]) -> int:
    classes = knn_kpp(X_train, Y_train, vect, nbr_voisins, distance)
    return int(np.bincount(classes).argmax())

def knn_predict(X_train : np.ndarray, Y_train : np.ndarray, X_test : np.ndarray, nbr_voisins : int,distance : Callable[[np.ndarray, np.ndarray], float]) -> np.ndarray:
    prediction = []
    for vect in X_test :
        pred = knn_predict_un_vect(X_train, Y_train, vect, nbr_voisins, distance)
        prediction.append(pred)
    return np.array(prediction)

def initialiser_centres(X : np.ndarray, k : int) -> np.ndarray:
    X_melange = X.copy()
    np.random.shuffle(X_melange)
    return X_melange[:k]

def assigner_clusters(X : np.ndarray, centres : np.ndarray, distance : Callable[[np.ndarray, np.ndarray], float]) -> np.ndarray:
    clusters = []
    for x in X :
        distance_centre = []
        for c in centres :
            d = distance(x, c)
            distance_centre.append(d)
        indice_centre = distance_centre.index(min(distance_centre))
        clusters.append(indice_centre)
    return np.array(clusters)

def maj_centres(X: np.ndarray, clusters: np.ndarray, k: int) -> np.ndarray:
    centres = []
    for i in range(k) :
        if i in clusters :
            cluster = np.where(clusters == i)[0]
            vects_custer = X[cluster]
            vect_moyen = np.mean(vects_custer, axis=0)
            centres.append(vect_moyen)
        else :
            indice = random.randint(0, X.shape[0]-1)
            centres.append(X[indice])
    return np.array(centres)


def kmeans(X : np.ndarray, nbr_centres : int, distance : Callable[[np.ndarray, np.ndarray], float], max_iter : int = 100) -> Tuple[np.ndarray, np.ndarray]:
    centres = initialiser_centres(X, nbr_centres)
    clusters = np.zeros(len(X), dtype=int) # Valeur par défaut pour enelver l'avertissement.
    for i in range(max_iter):
        clusters = assigner_clusters(X, centres, distance)
        centres = maj_centres(X, clusters, nbr_centres)
    return (centres, clusters)




"""

classification.py

# =========================
#   3. VOTE MAJORITAIRE
# =========================

def predict_method(X_train: np.ndarray,
                   Y_train: np.ndarray,
                   X_test: np.ndarray,
                   k: int,
                   distance: Callable[[np.ndarray, np.ndarray], float]) -> np.ndarray:

    Prédit les classes de X_test pour UNE méthode de descripteur (E34, F0, etc.).

    Doit :
    - utiliser knn_predict avec les paramètres fournis
    - retourner le vecteur de prédictions (Y_pred) pour cette méthode

    # TODO : appeler knn_predict et retourner les prédictions
    pass


def vote_majoritaire(predictions: List[int]) -> int:

    Calcule la classe finale à partir de plusieurs prédictions (une par méthode).

    Paramètres :
    - predictions : liste des classes prédites par chaque méthode pour un même échantillon

    Doit :
    - compter combien de fois apparaît chaque classe
    - retourner la classe qui apparaît le plus souvent
    - en cas d'égalité, tu peux décider d'une règle simple (par ex. la plus petite classe)

    # TODO : compter les occurrences et choisir la classe majoritaire
    pass


def predict_vote(liste_Y_pred: List[np.ndarray]) -> np.ndarray:

    Combine les prédictions de plusieurs méthodes par vote majoritaire.

    Paramètres :
    - liste_Y_pred : liste de vecteurs de prédictions,
      par exemple [Y_pred_E34, Y_pred_F0, Y_pred_F2, Y_pred_GFD, Y_pred_SA]

    Doit :
    - vérifier que tous les vecteurs de prédictions ont la même taille
    - pour chaque indice i :
        - récupérer les prédictions de chaque méthode : [Y_pred_E34[i], Y_pred_F0[i], ...]
        - appeler vote_majoritaire sur cette liste
        - stocker la classe finale dans un tableau
    - retourner le vecteur final de prédictions après vote (np.ndarray)

    # TODO : boucler sur les index, appliquer vote_majoritaire, construire le vecteur final
    pass
"""
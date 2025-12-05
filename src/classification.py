"""
classification.py

Regroupe toutes les fonctions de classification du projet :

- k-plus-proches voisins (k-NN)
- Nuées dynamiques (k-means)
- Vote majoritaire entre plusieurs méthodes de descripteurs

Ces fonctions permettent d'entraîner et de tester les classifieurs
sur les données extraites auparavant.
"""
import numpy as np
import random
from typing import Callable, Tuple, List

def knn_distance_all(matrice_train : np.ndarray, vect : np.ndarray, distance : Callable[[np.ndarray, np.ndarray], float]) -> np.ndarray :
    """
    Calcule les distances entre un vecteur test (vect) et tous les vecteurs d'entraînement (matrix_train).
    Args :
        matrix_train (np.ndarray) : vecteurs d'entraînement.
        vect (np.ndarray) : vecteur à comparer.
        distance (callable) : fonction de distance.
    Returns :
        np.ndarray : tableau de toutes les distances.
    """
    distances = []              # Liste des distances.
    for x in matrice_train :    # On boucle sur l'ensemble des vecteurs de la matrice d'entrainement.
        d = distance(x, vect)   # Calcule de la distance entre le vect et le vecteur sur le
        distances.append(d)     # Ajout à la liste des distances.
    return np.array(distances)

def knn_kpp(X_train : np.ndarray, Y_train : np.ndarray, vect : np.ndarray, nbr_voisins : int, distance : Callable[[np.ndarray, np.ndarray], float]) -> np.ndarray :
    """
    Sélectionne les k plus proches voisins d’un vecteur en calculant les distances puis trie par ordre croissant et renvoie les classes des k meilleurs voisins.
    Args :
        X_train (np.ndarray) : vecteurs d'entraînement.
        Y_train (np.ndarray) : classes associées.
        vect (np.ndarray) : vecteur test.
        nbr_voisins (int) : k.
        distance (callable) : fonction de distance.
    Returns :
        np.ndarray : classes des k voisins.
    """
    distances = knn_distance_all(X_train, vect, distance)   # Calcule de la distance de vect avec les vecteurs de la matrice X_train.
    indices_tries = np.argsort(distances)                   # On prends les indices des distances qui on été trié par ordre croissant.
    knn_indices = indices_tries[:nbr_voisins]               # On prends les voisins les plus proches.
    return Y_train[knn_indices]

def knn_predict_un_vect(X_train : np.ndarray, Y_train : np.ndarray, vect : np.ndarray, nbr_voisins : int, distance : Callable[[np.ndarray, np.ndarray], float]) -> int:
    """
    Prédit la classe d’un seul vecteur test via k-NN en récupèrant les k voisinspuis en faisant un vote majoritaire sur les classes.
    Args :
        X_train (np.ndarray) : vecteurs d'entraînement.
        Y_train (np.ndarray) : classes associées.
        vect (np.ndarray) : vecteur test.
        nbr_voisins (int) : k.
        distance (callable) : fonction de distance.
    Returns :
        int : classe prédite.
    """
    classes = knn_kpp(X_train, Y_train, vect, nbr_voisins, distance)    # Donne les k plus proches voisins.
    return int(np.bincount(classes).argmax())                           # Donne le voisins qui revient le plus

def knn_predict(X_train : np.ndarray, Y_train : np.ndarray, X_test : np.ndarray, nbr_voisins : int, distance : Callable[[np.ndarray, np.ndarray], float]) -> np.ndarray:
    """
    Prédit les classes d'un ensemble de vecteurs test via k-NN en appliquant la prédiction unitaire sur chaque vecteur de X_test.
    Args :
        X_train (np.ndarray) : vecteurs d'entraînement.
        Y_train (np.ndarray) : classes associées.
        X_test (np.ndarray) : vecteurs de test.
        vect (np.ndarray) : vecteur test.
        nbr_voisins (int) : nombre de voisins.
        distance (callable) : fonction de distance.
    Returns :
        np.ndarray : classes prédites.
    """
    prediction = []
    for vect in X_test :            # Iteration sur les vecteurs contenus dans la matrice de test.
        pred = knn_predict_un_vect(X_train, Y_train, vect, nbr_voisins, distance) # Donne la prédiction du vecteur sur lequel on itére.
        prediction.append(pred)     # Ajout de la valeur prédite pour le vecteur à la liste des prédiction
    return np.array(prediction)

def initialiser_centres(X : np.ndarray, k : int) -> np.ndarray:
    """
    Initialise les centres du k-means.
    Args :
        X (np.ndarray) : données.
        k (int) : nombre de centres.
    Returns :
        np.ndarray : centres initiaux.
    """
    X_melange = X.copy()            # Copie la matrice X.
    np.random.shuffle(X_melange)    # Mélange les vecteurs de la matrice X.
    return X_melange[:k]            # Renvoie k vecteurs de la matrice mélangée.

def assigner_clusters(X : np.ndarray, centres : np.ndarray, distance : Callable[[np.ndarray, np.ndarray], float]) -> np.ndarray:
    """
    Assigne chaque vecteur au centre le plus proche en calculant la distance entre x et chaque centre puis choisit le centre minimal.
    Args :
        X (np.ndarray) : données.
        centres (np.ndarray) : centres initiaux.
        distance (callable) : fonction de distance.
    Returns :
        np.ndarray : tableau avec le cluster de chaque vecteur.
    """
    clusters = []
    for x in X : # On itére sur l'ensemble des vecteurs de la matrice X.
        distance_centre = []
        for c in centres :              # On itére sur l'ensemble des centres 
            d = distance(x, c)          # Calcule de la distance entre le vecteur sur lequel on itère et le centre sur lequel on itére.
            distance_centre.append(d)   # Ajout du résultat.
        indice_centre = distance_centre.index(min(distance_centre)) # On cherche l'indice du centre qui a la plus petite distance avec le vecteur.
        clusters.append(indice_centre)                              # Ajout de l'indice du centre (centre de cluster) le plus proche du vecteur.
    return np.array(clusters) # On retourne la liste des clusters de chaque vecteurs. (X[0]= vect1, clusters[0]= cluster du vect1)

def maj_centres(X: np.ndarray, clusters: np.ndarray, k: int) -> np.ndarray:
    """
    Met à jour les centres du k-means. Pour chaque cluster i on récupère les vecteurs du cluster puis on calcule leur moyenne.
    Args :
        X (np.ndarray) : données.
        clusters (np.ndarray) : tableau avec le cluster de chaque vecteur.
        k (int) : nbr de clusters.
    Returns :
        np.ndarray : nouveaux centres.
    """
    centres = []
    for i in range(k) :     # On itère sur chaque numéro de cluster possible.
        if i in clusters :  # Si le cluster a bien des vecteurs qui lui sont associés.
            cluster = np.where(clusters == i)[0]        # Récupération des indices des vecteurs qui sont dans le cluster.
            vects_custer = X[cluster]                   # Récupération des vecteurs du cluster
            vect_moyen = np.mean(vects_custer, axis=0)  # Calcule du vecteur moyen du cluster.
            centres.append(vect_moyen)      # Ajout du nouveau centre à la liste des nouveaux centres.
        else :              # Si le cluster n'a pas de vecteurs associés.
            indice = random.randint(0, X.shape[0]-1)    # On prend un indice au hazard dans la liste de vecteurs.
            centres.append(X[indice])                   # On ajout le vecteur pris au hazard dans la liste des nouveaux centres.
    return np.array(centres) # Retourne la liste des nouveaux centres.

def kmeans(X : np.ndarray, nbr_centres : int, distance : Callable[[np.ndarray, np.ndarray], float], max_iter : int = 100) -> Tuple[np.ndarray, np.ndarray]:
    """
    Algorithme principal de k-means.
    1. Initialise les centres.
    2. Répète :
        - Assignation des clusters.
        - Mise à jour des centres.
    3. Renvoie les centres finaux et les clusters.
    Args :
        X (np.ndarray) : données.
        nbr_centres (int) : nbr de centres.
        distance (callable) : fonction de distance.
        max_iter (int) : nbr max d'itérations.
    Returns :
        Tuple[np.ndarray, np.ndarray] : (centres, clusters).
    """
    centres = initialiser_centres(X, nbr_centres)   # Initialisation des centres.
    clusters = np.zeros(len(X), dtype=int)          # Valeur par défaut pour enelver l'avertissement. (Car si max_iter= 0 clusters n'est pas défini)
    for i in range(max_iter):
        clusters = assigner_clusters(X, centres, distance)  # On assigne un cluster à chaque vecteur.
        centres = maj_centres(X, clusters, nbr_centres)     # Mise à jour des centres.
    return (centres, clusters) # Retourne les centres des clusters ainsi que les vecteurs composant les clusters.

def kmeans_une_methode(X: np.ndarray, Y: np.ndarray, nbr_centres: int, distance : Callable[[np.ndarray, np.ndarray], float], max_iter : int = 100) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Applique k-means sur une méthode de descripteurs et associe chaque cluster à une classe majoritaire pour produire des prédictions supervisées.

    Args:
        X (np.ndarray) : Matrice des descripteurs.
        Y (np.ndarray) : Vecteur des classes réelles.
        nbr_centres (int) : Nombre de centres (k) pour k-means.
        distance (Callable) : Fonction de distance utilisée pour le clustering.
        max_iter (int) : Nombre maximal d'itérations du k-means.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray] :
            - centres (np.ndarray) : Centres finaux du k-means.
            - clusters (np.ndarray) : Assignment de chaque vecteur au cluster.
            - Y_pred (np.ndarray) : Classes prédites via mapping cluster → classe majoritaire.
    """
    centres, clusters = kmeans(X,nbr_centres, distance, max_iter)
    mapping = np.zeros(nbr_centres, dtype=int)
    Y_pred = np.zeros_like(Y)
    for i in range(nbr_centres):
        indices = np.where(clusters == i)[0]
        classes = Y[indices]
        if len(classes) > 0:
            classe_majoritaire = np.bincount(classes).argmax()
            mapping[i] = classe_majoritaire

    for j in range(len(Y)):
        cluster_point = clusters[j]
        Y_pred[j] = mapping[cluster_point]
    
    return centres, clusters, Y_pred

def predict_method(X_train : np.ndarray, Y_train : np.ndarray, X_test : np.ndarray, nbr_voisins : int, distance : Callable[[np.ndarray, np.ndarray], float]) -> np.ndarray:
    """
    Applique k-NN sur une méthode de descripteur donnée.(Permets juste d'empacter le code.)
    Args :
        X_train (np.ndarray) : vecteurs d'entraînement.
        Y_train (np.ndarray) : classes associées.
        X_test (np.ndarray) : vecteurs de test.
        nbr_voisins (int) : nombre de voisins.
        distance (callable) : fonction de distance.
    Returns :
        np.ndarray : classes prédites pour chaque vecteurs de X_test.
    """
    prediction = knn_predict(X_train, Y_train, X_test, nbr_voisins, distance)
    return prediction

def vote_majoritaire(predictions: List[int]) -> int:
    """
    Renvoie la classe majoritaire dans une liste de classes.
    Args :
        predictions (List[int]) : liste de classes.
    Returns :
        int : classe choisie.
    """
    comptage = np.bincount(predictions) # Compte le nombre d'apparition de chaque valeurs.
    return int(np.argmax(comptage))

def predict_vote(liste_Y_pred: List[np.ndarray]) -> np.ndarray:
    """
    Combine les prédictions de plusieurs méthodes par vote majoritaire.
    Pour chaque index :
        - On récupère les prédictions des méthodes.
        - Puis on applique vote_majoritaire.
    Args :
        liste_Y_pred (List[np.ndarray]) : prédictions par méthode.
    Returns :
        np.ndarray : prédictions finales.
    """
    size = liste_Y_pred[0].shape[0] # Récupère la taille de la première ligne.
    predictions_vects = []
    for met in liste_Y_pred : # Itération sur toutes les méthodes.
        if met.shape[0] != size : # Test si la méthode est de la meme taille que la première.
            raise ValueError("Erreur: les vecteurs n'ont pas tous la même taille.")
    for i in range(size): # Itération sur chaque indice de colonne de la matrice.
        predictions_vect = []
        for met in liste_Y_pred :                       # Itération sur chaque ligne de la matrice.
            predictions_vect.append(met[i])             # Ajout de la prédiction à la liste des prédictions.
        prediction_vect = vote_majoritaire(predictions_vect)    # Choix de la prédiction la plus présente.
        predictions_vects.append(prediction_vect)               # Ajout de la prédiction pour ce vecteur.
    return np.array(predictions_vects)

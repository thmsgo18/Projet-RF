"""
main.py

Point d'entrée du projet.
1) Charge les données de Bdshape via les modules du dossier src.
2) Prépare les ensembles d'apprentissage et de test.
3) Propose un menu en ligne de commande pour :
  - K-NN sur chaque méthode.
  - K-means avec un nombre de centres donné.
  - K-means avec un nombre de centres = nombre de classes.
  - Vote majoritaire à partir des prédictions k-NN.
"""

import numpy as np
import src.lecture as lecture
import src.dataset as dataset
import src.distance as distance
import src.classification as classif

from typing import Callable

def taux_reconnaissance(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calcule la proportion de bonnes prédictions entre y_true et y_pred.

    Args:
        y_true (np.ndarray): vraies classes.
        y_pred (np.ndarray): classes prédites.

    Returns:
        float: taux de reconnaissance.
    """
    if y_true.shape != y_pred.shape:    # Test pour éviter tout bug si y_true et y_pred n'ont pas la meme taille.
        raise ValueError("y_true et y_pred doivent avoir la même taille.")
    
    nbr_valide = 0          # Initialisation du nombre de bonne reconnaissance.
    for v in range(y_true.shape[0]) :   # On parcourt les deux listes.
        if y_true[v] == y_pred[v] :     # Test si la valeur à l'indice v est égal pour les deux listes. (bonne reconnaissance)
            nbr_valide +=1              # Incrémentation.
    return nbr_valide/y_true.shape[0]   # Retourne le taux.

def rappel_precision(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calcule la précision, le rappel et le F-score pour un problème de classification multi-classes.
    Args :
        y_true (np.ndarray) : vecteur des vraies étiquettes.
        y_pred (np.ndarray) : vecteur des étiquettes prédites.

    Returns :
        precision (np.ndarray) : précision par classe.
        rappel (np.ndarray)    : rappel par classe.
        fscore (np.ndarray)    : F-score par classe.
    """

    classes = np.unique(y_true)
    n_classes = len(classes)

    precision = np.zeros(n_classes)
    rappel = np.zeros(n_classes)
    fscore = np.zeros(n_classes)

    for i, c in enumerate(classes):
        VP = np.sum((y_pred == c) & (y_true == c))
        FP = np.sum((y_pred == c) & (y_true != c))
        FN = np.sum((y_pred != c) & (y_true == c))

        if VP + FP > 0: # Precision.
            precision[i] = VP / (VP + FP)

        if VP + FN > 0: # Rappel.
            rappel[i] = VP / (VP + FN)

        if precision[i] + rappel[i] > 0: # F-score
            fscore[i] = 2 * precision[i] * rappel[i] / (precision[i] + rappel[i])

    return precision, rappel, fscore

def preparer_indices_train_test(N: int, ratio: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    """
    Génère les indices train/test en mélangeant les données selon un ratio donné.

    Args:
        N (int): Nombre total d'échantillons.
        ratio (float, optionnel): Proportion d'échantillons en apprentissage. Par défaut ratio = 80 %

    Returns:
        tuple[np.ndarray, np.ndarray]:
            - indices_train : Indices des échantillons d'apprentissage.
            - indices_test  : Indices des échantillons de test.
    """
    taille_train = int(N * ratio)   # Calcule de la taille de la partie de train.
    indices = list(range(0, N))     # Création de la liste d'indices.
    np.random.shuffle(indices)      # Mélange de la liste d'indices.

    # Création de la liste d'indices pour la partie train et pour la partie test :
    train = indices[:taille_train]
    test = indices[taille_train:]

    return np.array(train), np.array(test) # Retourne les deux listes.

def run_knn_une_methode(X: np.ndarray, Y: np.ndarray, indices_train: np.ndarray, indices_test: np.ndarray, nbr_voisins: int, distance : Callable[[np.ndarray, np.ndarray], float]) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Exécute k-NN sur les vecteurs d'une méthode et renvoie les classes réelles, les prédictions et le taux de reconnaissance.

    Args:
        X (np.ndarray) : Vecteurs complets.
        Y (np.ndarray) : Classes associés.
        indices_train (np.ndarray) : Indices sélectionnés pour l'entraînement.
        indices_test (np.ndarray) : Indices sélectionnés pour les tests.
        nbr_voisins (int) : Nombre de voisins pour k-NN.
        distance (Callable) : Fonction de distance utilisée.

    Returns:
        tuple[np.ndarray, np.ndarray, float] :
            - y_test (np.ndarray) : Classes réelles du test.
            - y_pred (np.ndarray) : Prédictions k-NN.
            - taux_reco (float) : Taux de reconnaissance obtenu.
    """
    # Extraction des vecteurs (et des classes associées) pour la partie train et test le tout pour une seule méthode :
    X_train = X[indices_train]
    X_test = X[indices_test]
    Y_train = Y[indices_train]
    Y_test = Y[indices_test]

    Y_pred = classif.knn_predict(X_train, Y_train, X_test, nbr_voisins, distance)   # Lancement de l'algorithme k-nn pour cette données de cette méthode.
    taux_reco = taux_reconnaissance(Y_test, Y_pred)                                 # Calcule du taux de réussite.

    return Y_test, Y_pred, taux_reco

def run_vote_majoritaire(liste_Y_pred: list[np.ndarray], Y_test: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Combine plusieurs prédictions par vote majoritaire et renvoie les prédictions finales ainsi que le taux obtenu.

    Args:
        liste_Y_pred (list[np.ndarray]) : Liste des prédictions par méthode.
        Y_test (np.ndarray) : Classes réelles.

    Returns:
        tuple[np.ndarray, float] :
            - Y_pred_vote : Classes prédites après vote.
            - taux_reco : Taux de reconnaissance du vote.
    """
    Y_pred_vote = classif.predict_vote(liste_Y_pred)        # Lancement de l'algorithme de vote majoritaire.
    taux_reco = taux_reconnaissance(Y_test, Y_pred_vote)    # Calcule du taux de réussite.
    return Y_pred_vote, taux_reco

def main():
    """
    Menu interactif permettant d'exécuter :
      - k-NN sur toutes les méthodes.
      - k-means avec k choisi.
      - k-means avec k = nombre de classes.
      - Vote majoritaire entre les méthodes.

    Ne prend aucun argument et ne renvoie rien.
    """
    # Paramètres par défaut :

    ratio = 0.8
    fonction_distance = distance.distance_euclidienne
    max_iter = 100

    # Chargement des données :
    data = lecture.load_data() # Extractions des données à partir du dossier Bdshape.

    E34 = dataset.get_dataset(data, "E34")  # Extraction des données de la méthode E34.
    F0  = dataset.get_dataset(data, "F0")   # Extraction des données de la méthode F0.
    F2  = dataset.get_dataset(data, "F2")   # Extraction des données de la méthode F2.
    GFD = dataset.get_dataset(data, "GFD")  # Extraction des données de la méthode GFD.
    SA  = dataset.get_dataset(data, "SA")   # Extraction des données de la méthode SA.

    # Séparation entre les vecteurs (X_met) et les classes de ces vecteurs (Y_met).
    X_E34, Y_E34 = E34
    X_F0, Y_F0 = F0
    X_F2, Y_F2 = F2
    X_GFD, Y_GFD = GFD
    X_SA, Y_SA = SA

    N = Y_E34.shape[0]      # Même taille N pour toutes les méthodes.
    indices_train, indices_test = preparer_indices_train_test(N, ratio) # Création des indices de test et de train.

    # Menu :
    while True:
            print("\n ** Paramètres par défaut : ** ")
            print(f"  - ratio train/test = {ratio}")
            print(f"  - distance         = {fonction_distance.__name__}")
            print(f"  - max_iter k-means = {max_iter}")

            print("\n================= MENU =================")
            print("1 - k-NN (toutes les méthodes)")
            print("2 - k-means (k choisi)")
            print("3 - k-means (k = nombre de classes)")
            print("4 - Vote majoritaire (à partir de k-NN)")
            print("0 - Quitter")
            choix = input("Votre choix : ").strip()

            # 1) k-NN
            if choix == "1":
                try:
                    nbr_voisins = int(input("Nombre de voisins : ")) # On demande à l'utilisateur de renseigner le nombre de voisins qu'il souhait.
                except ValueError: # En cas d'erreur.
                    print("Entrée invalide.")
                    continue
                print("\n********** KNN **********\n")

                print("\nConfiguration :") # Rappel de la configuration utilisée pour cet algo.
                print(f"    - Fonction de Distance : {fonction_distance.__name__}")
                print(f"    - Nombre de voisins    : {nbr_voisins}")
                print(f"    - Ratio train/test     : {ratio}")

                # Calcule du taux de reconnaissance pour chaque méthodes en utilisant l'algo knn :
                Reco_E34_Knn = run_knn_une_methode(X_E34, Y_E34, indices_train, indices_test, nbr_voisins, fonction_distance)
                Reco_F0_Knn  = run_knn_une_methode(X_F0,  Y_F0,  indices_train, indices_test, nbr_voisins, fonction_distance)
                Reco_F2_Knn  = run_knn_une_methode(X_F2,  Y_F2,  indices_train, indices_test, nbr_voisins, fonction_distance)
                Reco_GFD_Knn = run_knn_une_methode(X_GFD, Y_GFD, indices_train, indices_test, nbr_voisins, fonction_distance)
                Reco_SA_Knn  = run_knn_une_methode(X_SA,  Y_SA,  indices_train, indices_test, nbr_voisins, fonction_distance)

                print("\n=== Méthode E34 ===")
                print(f"    - Taux de reconnaissance = {Reco_E34_Knn[2]:.2f}")

                print("\n=== Méthode F0 ===")
                print(f"    - Taux de reconnaissance = {Reco_F0_Knn[2]:.2f}")

                print("\n=== Méthode F2 ===")
                print(f"    - Taux de reconnaissance = {Reco_F2_Knn[2]:.2f}")

                print("\n=== Méthode GFD ===")
                print(f"    - Taux de reconnaissance = {Reco_GFD_Knn[2]:.2f}")

                print("\n=== Méthode SA ===")
                print(f"    - Taux de reconnaissance = {Reco_SA_Knn[2]:.2f}")

            # 2) k-means (k choisi)
            elif choix == "2":
                try:
                    k = int(input("Nombre de centres (k) : ")) # On demande à l'utilisateur de renseigner le nombre de centres qu'il souhait.
                except ValueError: # En cas d'erreur.
                    print("Entrée invalide.")
                    continue

                print("\n********** K-MEANS (k libre) **********\n")

                print(f"Configuration :") # Rappel de la configuration utilisée pour cet algo.
                print(f"    - Nombre de centres = {k}")
                print(f"    - Distance utilisée = {fonction_distance.__name__}")
                print(f"    - max_iter          = {max_iter}")
                
                # Lancement de l'algorithme kmeans, avec k centres (valeurs renseignée par le user) et on récupère la prédiction le tout pour chaque méthodes :
                _, _, E34_Y_pred = classif.kmeans_une_methode(X_E34, Y_E34, k, fonction_distance, max_iter)
                _, _, F0_Y_pred  = classif.kmeans_une_methode(X_F0,  Y_F0,  k, fonction_distance, max_iter)
                _, _, F2_Y_pred  = classif.kmeans_une_methode(X_F2,  Y_F2,  k, fonction_distance, max_iter)
                _, _, GFD_Y_pred = classif.kmeans_une_methode(X_GFD, Y_GFD, k, fonction_distance, max_iter)
                _, _, SA_Y_pred  = classif.kmeans_une_methode(X_SA,  Y_SA,  k, fonction_distance, max_iter)

                # Calcule du taux de reconnaissance pour chaque méthode :
                Reco_E34_Kmeans = taux_reconnaissance(Y_E34, E34_Y_pred)
                Reco_F0_Kmeans  = taux_reconnaissance(Y_F0,  F0_Y_pred)
                Reco_F2_Kmeans  = taux_reconnaissance(Y_F2,  F2_Y_pred)
                Reco_GFD_Kmeans = taux_reconnaissance(Y_GFD, GFD_Y_pred)
                Reco_SA_Kmeans  = taux_reconnaissance(Y_SA,  SA_Y_pred)

                print("\n=== Méthode E34 ===")
                print(f"    - Taux de reconnaissance = {Reco_E34_Kmeans:.2f}")

                print("\n=== Méthode F0 ===")
                print(f"    - Taux de reconnaissance = {Reco_F0_Kmeans:.2f}")

                print("\n=== Méthode F2 ===")
                print(f"    - Taux de reconnaissance = {Reco_F2_Kmeans:.2f}")

                print("\n=== Méthode GFD ===")
                print(f"    - Taux de reconnaissance = {Reco_GFD_Kmeans:.2f}")

                print("\n=== Méthode SA ===")
                print(f"    - Taux de reconnaissance = {Reco_SA_Kmeans:.2f}")

            # 3) k-means (k = nbr classes)

            elif choix == "3":
                k_classes = len(np.unique(Y_E34)) # Récupération du nombre de classes pour avoir autant de centres que de classes.

                print("\n**** K-MEANS (k = nb classes) ****\n")

                print(f"Configuration :") # Rappel de la configuration utilisée pour cet algo.
                print(f"    - Nombre de centres = {k_classes}")
                print(f"    - Distance utilisée = {fonction_distance.__name__}")
                print(f"    - max_iter          = {max_iter}")

                # Lancement de l'algorithme kmeans, avec k = nbr de classes, et on récupère la prédiction le tout pour chaque méthodes :
                _, _, E34_Y_pred = classif.kmeans_une_methode(X_E34, Y_E34, k_classes, fonction_distance, max_iter)
                _, _, F0_Y_pred  = classif.kmeans_une_methode(X_F0,  Y_F0,  k_classes, fonction_distance, max_iter)
                _, _, F2_Y_pred  = classif.kmeans_une_methode(X_F2,  Y_F2,  k_classes, fonction_distance, max_iter)
                _, _, GFD_Y_pred = classif.kmeans_une_methode(X_GFD, Y_GFD, k_classes, fonction_distance, max_iter)
                _, _, SA_Y_pred  = classif.kmeans_une_methode(X_SA,  Y_SA,  k_classes, fonction_distance, max_iter)

                # Calcule du taux de reconnaissance pour chaque méthode :
                Reco_E34_Kmeans = taux_reconnaissance(Y_E34, E34_Y_pred)
                Reco_F0_Kmeans  = taux_reconnaissance(Y_F0,  F0_Y_pred)
                Reco_F2_Kmeans  = taux_reconnaissance(Y_F2,  F2_Y_pred)
                Reco_GFD_Kmeans = taux_reconnaissance(Y_GFD, GFD_Y_pred)
                Reco_SA_Kmeans  = taux_reconnaissance(Y_SA,  SA_Y_pred)

                print("\n=== Méthode E34 ===")
                print(f"    - Taux de reconnaissance = {Reco_E34_Kmeans:.2f}")

                print("\n=== Méthode F0 ===")
                print(f"    - Taux de reconnaissance = {Reco_F0_Kmeans:.2f}")

                print("\n=== Méthode F2 ===")
                print(f"    - Taux de reconnaissance = {Reco_F2_Kmeans:.2f}")

                print("\n=== Méthode GFD ===")
                print(f"    - Taux de reconnaissance = {Reco_GFD_Kmeans:.2f}")

                print("\n=== Méthode SA ===")
                print(f"    - Taux de reconnaissance = {Reco_SA_Kmeans:.2f}")

            # 4) Vote majoritaire

            elif choix == "4":
                try:
                    nbr_voisins = int(input("Nombre de centres (k) : ")) # On demande à l'utilisateur de renseigner le nombre de voisins qu'il souhait.
                except ValueError: # En cas d'erreur.
                    print("Entrée invalide.")
                    continue

                print("\n********** Vote Majoritaire **********\n")

                # Calcule du taux de reconnaissance pour chaque méthodes en utilisant l'algo knn :
                E34_Y_test, E34_Y_pred, _ = run_knn_une_methode(X_E34, Y_E34, indices_train, indices_test, nbr_voisins, fonction_distance)
                _,        F0_Y_pred,  _   = run_knn_une_methode(X_F0,  Y_F0,  indices_train, indices_test, nbr_voisins, fonction_distance)
                _,        F2_Y_pred,  _   = run_knn_une_methode(X_F2,  Y_F2,  indices_train, indices_test, nbr_voisins, fonction_distance)
                _,        GFD_Y_pred, _   = run_knn_une_methode(X_GFD, Y_GFD, indices_train, indices_test, nbr_voisins, fonction_distance)
                _,        SA_Y_pred,  _   = run_knn_une_methode(X_SA,  Y_SA,  indices_train, indices_test, nbr_voisins, fonction_distance)

                # Création de la liste de toutes les prédictions de toutes les méthodes :
                liste_predictions = [
                    E34_Y_pred,
                    F0_Y_pred,
                    F2_Y_pred,
                    GFD_Y_pred,
                    SA_Y_pred
                ]

                Y_pred_vote, taux_reco = run_vote_majoritaire(liste_predictions, E34_Y_test) # Calcule du taux de reconnaissance.

                print("Prédiction finale par vote majoritaire :", Y_pred_vote)
                print(f"Taux de reconnaissance (vote) : {taux_reco:.2f}")

            # Quitter
            elif choix == "0":
                print("Fin du programme.")
                break
            else:
                print("Choix invalide, réessayez.")

if __name__ == "__main__":
    main()

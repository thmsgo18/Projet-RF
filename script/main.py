import numpy as np
import src.lecture as lecture
import src.dataset as dataset
import src.distance as distance
import src.classification as classif

from typing import Callable

def taux_reconnaissance(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true et y_pred doivent avoir la même taille.")
    nbr_valide = 0
    for v in range(y_true.shape[0]) :
        if y_true[v] == y_pred[v] :
            nbr_valide +=1
    return nbr_valide/y_true.shape[0]

def preparer_indices_train_test(N: int, ratio: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    taille_train = int(N * ratio)
    indices = list(range(0, N))
    np.random.shuffle(indices)
    train = indices[:taille_train]
    test = indices[taille_train:]
    return np.array(train), np.array(test)

def run_knn_une_methode(X: np.ndarray, Y: np.ndarray, indices_train: np.ndarray, indices_test: np.ndarray, nbr_voisins: int, distance : Callable[[np.ndarray, np.ndarray], float]) -> tuple[np.ndarray, np.ndarray, float]:
    X_train = X[indices_train]
    X_test = X[indices_test]
    Y_train = Y[indices_train]
    Y_test = Y[indices_test]

    Y_pred = classif.knn_predict(X_train, Y_train, X_test, nbr_voisins, distance)
    taux_reco = taux_reconnaissance(Y_test, Y_pred)

    return Y_test, Y_pred, taux_reco

def run_vote_majoritaire(liste_Y_pred: list[np.ndarray], Y_test: np.ndarray) -> tuple[np.ndarray, float]:
    Y_pred_vote = classif.predict_vote(liste_Y_pred)
    taux_reco = taux_reconnaissance(Y_test, Y_pred_vote)
    return Y_pred_vote, taux_reco

def main():
    # Paramètres par défaut
    nbr_voisins = 3
    ratio = 0.8
    fonction_distance = distance.distance_euclidienne
    max_iter = 100

    # Chargement des données
    data = lecture.load_data()
    E34 = dataset.get_dataset(data, "E34")
    F0  = dataset.get_dataset(data, "F0")
    F2  = dataset.get_dataset(data, "F2")
    GFD = dataset.get_dataset(data, "GFD")
    SA  = dataset.get_dataset(data, "SA")

    X_E34, Y_E34 = E34
    X_F0, Y_F0 = F0
    X_F2, Y_F2 = F2
    X_GFD, Y_GFD = GFD
    X_SA, Y_SA = SA

    # même N pour toutes les méthodes
    N = Y_E34.shape[0]
    indices_train, indices_test = preparer_indices_train_test(N, ratio)

    while True:
            print("\n ** Paramètres par défaut : ** ")
            print(f"  - k (k-NN)         = {nbr_voisins}")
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
                print("\n********** KNN **********\n")

                Reco_E34_Knn = run_knn_une_methode(X_E34, Y_E34, indices_train, indices_test, nbr_voisins, fonction_distance)
                Reco_F0_Knn  = run_knn_une_methode(X_F0,  Y_F0,  indices_train, indices_test, nbr_voisins, fonction_distance)
                Reco_F2_Knn  = run_knn_une_methode(X_F2,  Y_F2,  indices_train, indices_test, nbr_voisins, fonction_distance)
                Reco_GFD_Knn = run_knn_une_methode(X_GFD, Y_GFD, indices_train, indices_test, nbr_voisins, fonction_distance)
                Reco_SA_Knn  = run_knn_une_methode(X_SA,  Y_SA,  indices_train, indices_test, nbr_voisins, fonction_distance)

                print("\nConfiguration :")
                print(f"    - Fonction de Distance : {fonction_distance.__name__}")
                print(f"    - Nombre de voisins    : {nbr_voisins}")
                print(f"    - Ratio train/test     : {ratio}")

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
                    k = int(input("Nombre de centres (k) : "))
                except ValueError:
                    print("Entrée invalide.")
                    continue

                print("\n********** K-MEANS (k libre) **********\n")
                print(f"Configuration :")
                print(f"    - Nombre de centres = {k}")
                print(f"    - Distance utilisée = {fonction_distance.__name__}")
                print(f"    - max_iter          = {max_iter}")

                _, _, E34_Y_pred = classif.kmeans_une_methode(X_E34, Y_E34, k, fonction_distance, max_iter)
                _, _, F0_Y_pred  = classif.kmeans_une_methode(X_F0,  Y_F0,  k, fonction_distance, max_iter)
                _, _, F2_Y_pred  = classif.kmeans_une_methode(X_F2,  Y_F2,  k, fonction_distance, max_iter)
                _, _, GFD_Y_pred = classif.kmeans_une_methode(X_GFD, Y_GFD, k, fonction_distance, max_iter)
                _, _, SA_Y_pred  = classif.kmeans_une_methode(X_SA,  Y_SA,  k, fonction_distance, max_iter)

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

            # 3) k-means (k = nb classes)

            elif choix == "3":

                k_classes = len(np.unique(Y_E34))

                print("\n**** K-MEANS (k = nb classes) ****\n")
                print(f"Configuration :")
                print(f"    - Nombre de centres = {k_classes}")
                print(f"    - Distance utilisée = {fonction_distance.__name__}")
                print(f"    - max_iter          = {max_iter}")

                _, _, E34_Y_pred = classif.kmeans_une_methode(X_E34, Y_E34, k_classes, fonction_distance, max_iter)
                _, _, F0_Y_pred  = classif.kmeans_une_methode(X_F0,  Y_F0,  k_classes, fonction_distance, max_iter)
                _, _, F2_Y_pred  = classif.kmeans_une_methode(X_F2,  Y_F2,  k_classes, fonction_distance, max_iter)
                _, _, GFD_Y_pred = classif.kmeans_une_methode(X_GFD, Y_GFD, k_classes, fonction_distance, max_iter)
                _, _, SA_Y_pred  = classif.kmeans_une_methode(X_SA,  Y_SA,  k_classes, fonction_distance, max_iter)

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
                print("\n********** Vote Majoritaire **********\n")

                E34_Y_test, E34_Y_pred, _ = run_knn_une_methode(X_E34, Y_E34, indices_train, indices_test, nbr_voisins, fonction_distance)
                _,        F0_Y_pred,  _   = run_knn_une_methode(X_F0,  Y_F0,  indices_train, indices_test, nbr_voisins, fonction_distance)
                _,        F2_Y_pred,  _   = run_knn_une_methode(X_F2,  Y_F2,  indices_train, indices_test, nbr_voisins, fonction_distance)
                _,        GFD_Y_pred, _   = run_knn_une_methode(X_GFD, Y_GFD, indices_train, indices_test, nbr_voisins, fonction_distance)
                _,        SA_Y_pred,  _   = run_knn_une_methode(X_SA,  Y_SA,  indices_train, indices_test, nbr_voisins, fonction_distance)

                liste_predictions = [
                    E34_Y_pred,
                    F0_Y_pred,
                    F2_Y_pred,
                    GFD_Y_pred,
                    SA_Y_pred
                ]

                Y_pred_vote, taux_Reco_ = run_vote_majoritaire(liste_predictions, E34_Y_test)

                print("Prédiction finale par vote majoritaire :", Y_pred_vote)
                print(f"Taux de reconnaissance (vote)         : {taux_Reco_:.2f}")

            # Quitter
            elif choix == "0":
                print("Fin du programme.")
                break

            else:
                print("Choix invalide, réessayez.")

if __name__ == "__main__":
    main()

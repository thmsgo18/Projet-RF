import numpy as np
import src.lecture as lecture
import src.dataset as dataset
import src.distance as distance
import src.classification as classif

from typing import Callable

def taux_reconnaissance(y_true: np.ndarray, y_pred: np.ndarray) -> float:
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
    nbr_voisins = 3
    ratio = 0.8
    fonction_distance = distance.distance_euclidienne

    data = lecture.load_data()
    E34 = dataset.get_dataset(data, "E34")
    F0 = dataset.get_dataset(data, "F0")
    F2 = dataset.get_dataset(data, "F2")
    GFD = dataset.get_dataset(data, "GFD")
    SA = dataset.get_dataset(data, "SA")

    X_E34, Y_E34 = E34
    X_F0, Y_F0 = F0
    X_F2, Y_F2 = F2
    X_GFD, Y_GFD = GFD
    X_SA, Y_SA = SA

    taille = E34[1].shape[0]
    indices_train, indices_test = preparer_indices_train_test(taille, ratio)
    Res_E34 = run_knn_une_methode(X_E34, Y_E34, indices_train, indices_test, nbr_voisins, fonction_distance)
    Res_F0 = run_knn_une_methode(X_F0, Y_F0, indices_train, indices_test, nbr_voisins, fonction_distance)
    Res_F2 = run_knn_une_methode(X_F2, Y_F2, indices_train, indices_test, nbr_voisins, fonction_distance)
    Res_GFD = run_knn_une_methode(X_GFD, Y_GFD, indices_train, indices_test, nbr_voisins, fonction_distance)
    Res_SA = run_knn_une_methode(X_SA, Y_SA, indices_train, indices_test, nbr_voisins, fonction_distance)

    print("\n********** KNN **********\n")

    print("\n=== Méthode E34 ===")
    print(f"    - Fonction de Distance : {fonction_distance.__name__}")
    print(f"    - Nombre de Voisin = {nbr_voisins}")
    print(f"    - Ratio train/test = {ratio}")
    print(f"    - Taux de reconnaissance = {Res_E34[2]:.2f}")

    print("\n=== Méthode F0 ===")
    print(f"    - Fonction de Distance : {fonction_distance.__name__}")
    print(f"    - Nombre de Voisin = {nbr_voisins}")
    print(f"    - Ratio train/test = {ratio}")
    print(f"    - Taux de reconnaissance = {Res_F0[2]:.2f}")

    print("\n=== Méthode F2 ===")
    print(f"    - Fonction de Distance : {fonction_distance.__name__}")
    print(f"    - Nombre de Voisin = {nbr_voisins}")
    print(f"    - Ratio train/test = {ratio}")
    print(f"    - Taux de reconnaissance = {Res_F2[2]:.2f}")

    print("\n=== Méthode GFD ===")
    print(f"    - Fonction de Distance : {fonction_distance.__name__}")
    print(f"    - Nombre de Voisin = {nbr_voisins}")
    print(f"    - Ratio train/test = {ratio}")
    print(f"    - Taux de reconnaissance = {Res_GFD[2]:.2f}")

    print("\n=== Méthode SA ===")
    print(f"    - Fonction de Distance : {fonction_distance.__name__}")
    print(f"    - Nombre de Voisin = {nbr_voisins}")
    print(f"    - Ratio train/test = {ratio}")
    print(f"    - Taux de reconnaissance = {Res_SA[2]:.2f}")

    list_prediction = [
        Res_E34[1],
        Res_F0[1],
        Res_F2[1],
        Res_GFD[1],
        Res_SA[1]
        ]
    
    Y_pred_vote, taux_reco = run_vote_majoritaire(list_prediction, Res_E34[0])

    print("\n********** Vote Majoritaire **********\n")
    print("Prédiction finale par vote majoritaire :", Y_pred_vote)
    print("Taux de reconnaissance :", taux_reco)


if __name__ == "__main__":
    main()

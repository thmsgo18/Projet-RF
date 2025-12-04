import numpy as np
import src.lecture as lecture
import src.dataset as dataset
import src.distance as distance
import src.classification as classif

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
    return (np.array(train), np.array(test))

def run_knn_une_methode(X: np.ndarray, Y: np.ndarray, indices_train: np.ndarray, indices_test: np.ndarray, k: int, distance) -> tuple[np.ndarray, np.ndarray, float]:
    X_train = X[indices_train]
    X_test = X[indices_test]
    Y_train = Y[indices_train]
    Y_test = Y[indices_test]

    return (np.array([]), np.array([]), 0.0)
"""
def run_knn_une_methode(X: np.ndarray,
                        Y: np.ndarray,
                        indices_train: np.ndarray,
                        indices_test: np.ndarray,
                        k: int,
                        distance) -> tuple[np.ndarray, np.ndarray, float]:

    - Construit X_train, Y_train, X_test, Y_test à partir des indices
    - Lance k-NN (predict_method)
    - Renvoie :
        - Y_test (vraies classes)
        - Y_pred (prédictions)
        - taux de reconnaissance pour cette méthode

def run_vote_majoritaire(liste_Y_pred: list[np.ndarray],
                         Y_test: np.ndarray) -> tuple[np.ndarray, float]:

    - Applique predict_vote sur la liste des prédictions par méthode
    - Compare avec Y_test
    - Renvoie :
        - Y_pred_vote : classes finales après vote
        - taux de reconnaissance du vote majoritaire

def main():
    - Charge les données (load_data)
    - Pour chaque méthode :
        - construit X, Y (get_dataset)
    - Prépare les indices train/test communs
    - Pour chaque méthode :
        - lance run_knn_une_methode
        - affiche le taux de reco
        - stocke Y_pred dans une liste
    - Lance run_vote_majoritaire
    - Affiche le taux de reco final après vote

if __name__ == "__main__":
    main()
"""
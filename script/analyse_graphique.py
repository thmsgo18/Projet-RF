"""
analyse_graphique.py

Script pour générer des graphiques à partir des fonctions déjà codées dans :
- script/main.py
- src/classification.py
- src/dataset.py
- src/lecture.py
- src/distance.py

On NE recode PAS le k-NN ou k-means ici.
On réutilise :
- taux_reconnaissance
- preparer_indices_train_test
- run_knn_une_methode
- kmeans_une_methode
"""

import numpy as np
import matplotlib.pyplot as plt

import src.lecture as lecture
import src.dataset as dataset
import src.distance as dist_mod
import src.classification as classif

# On réutilise les fonctions déjà faites dans main.py
from script.main import (
    taux_reconnaissance,
    preparer_indices_train_test,
    run_knn_une_methode,
)

# =========================
#   CONFIGURATION GLOBALE
# =========================

METHODES = ["E34", "F0", "F2", "GFD", "SA"]

# Paramètres pour les courbes
LISTE_K_KNN = [1, 3, 5, 7, 9]
LISTE_KMEANS = [2, 4, 6, 8, 10]
LISTE_RATIOS = [0.5, 0.6, 0.7, 0.8]

# Distances disponibles
DISTANCES = {
    "euclidienne": dist_mod.distance_euclidienne,
    "manhattan":   dist_mod.distance_manhattan,
    "chi2":        dist_mod.distance_chi2,
}

# Couleurs cohérentes par distance (pour les courbes)
DISTANCE_COLORS = {
    "euclidienne": "tab:blue",
    "manhattan":   "tab:red",
    "chi2":        "tab:green",
}

# Couleurs cohérentes par méthode (pour les barres)
METHODE_COLORS = {
    "E34": "tab:blue",
    "F0":  "tab:orange",
    "F2":  "tab:green",
    "GFD": "tab:red",
    "SA":  "tab:purple",
}

# Méthode de référence pour les courbes détaillées
METHODE_REF = "E34"

# Nombre d’itérations max pour k-means
MAX_ITER_KMEANS = 100


# =========================
#   PETITES FONCTIONS PLOT
# =========================

def plot_courbe_param_vs_taux(x_vals, y_vals, titre: str, xlabel: str, ylabel: str = "Taux de reconnaissance", color: str = "tab:blue"):
    """Trace une courbe simple (paramètre -> taux)."""
    plt.figure()
    plt.plot(x_vals, y_vals, marker="o", color=color)
    plt.title(titre)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True)
    plt.ylim(0.0, 1.0)


def plot_courbes_multi_dist(x_vals, dict_dist_to_taux: dict[str, list[float]], titre: str, xlabel: str,ylabel: str = "Taux de reconnaissance"):
    """Trace plusieurs courbes (une par distance) sur la même figure."""
    plt.figure()
    for nom_dist, y_vals in dict_dist_to_taux.items():
        color = DISTANCE_COLORS.get(nom_dist, None)
        plt.plot(x_vals, y_vals, marker="o", label=nom_dist, color=color)
    plt.title(titre)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True)
    plt.ylim(0.0, 1.0)


def plot_bar_taux_par_methode(taux_par_methode: dict[str, float], titre: str, ylabel: str = "Taux de reconnaissance"):
    """Trace un histogramme comparant les méthodes (une couleur par méthode)."""
    plt.figure()
    methodes = list(taux_par_methode.keys())
    valeurs = [taux_par_methode[m] for m in methodes]
    x = np.arange(len(methodes))

    colors = [METHODE_COLORS.get(m, "gray") for m in methodes]

    plt.bar(x, valeurs, color=colors)
    plt.xticks(x, methodes)
    plt.title(titre)
    plt.ylabel(ylabel)
    plt.ylim(0.0, 1.0)
    plt.grid(axis="y")


# =========================
#   MAIN D'ANALYSE
# =========================

def main():
    # ---------- 1) Charger les données une seule fois ----------
    data = lecture.load_data()
    datasets = {}
    for met in METHODES:
        X, Y = dataset.get_dataset(data, met)
        datasets[met] = (X, Y)

    # Méthode de référence
    X_ref, Y_ref = datasets[METHODE_REF]

    # Distance de référence
    dist_ref_name = "euclidienne"
    dist_ref_func = DISTANCES[dist_ref_name]

    # Pour k-NN, on fixe un ratio de base (comme dans ton main)
    ratio_ref = 0.8
    N = Y_ref.shape[0]
    idx_train_ref, idx_test_ref = preparer_indices_train_test(N, ratio_ref)

    # =========================================
    # A. k-NN sur la méthode de référence :
    #    Taux en fonction de k, pour chaque distance
    # =========================================

    dict_dist_to_taux_knn = {}
    for nom_dist, f_dist in DISTANCES.items():
        taux = []
        for k in LISTE_K_KNN:
            # On réutilise run_knn_une_methode de ton main
            _, _, t = run_knn_une_methode(
                X_ref,
                Y_ref,
                idx_train_ref,
                idx_test_ref,
                k,
                f_dist,
            )
            taux.append(t)
        dict_dist_to_taux_knn[nom_dist] = taux

    plot_courbes_multi_dist(
        LISTE_K_KNN,
        dict_dist_to_taux_knn,
        titre=f"k-NN sur {METHODE_REF} (ratio={ratio_ref})",
        xlabel="k (nombre de voisins)",
    )

    # =========================================
    # B. k-means sur la méthode de référence :
    #    Taux en fonction de k, pour chaque distance
    # =========================================

    dict_dist_to_taux_kmeans = {}
    for nom_dist, f_dist in DISTANCES.items():
        taux = []
        for k in LISTE_KMEANS:
            # On utilise kmeans_une_methode de classification.py
            _, _, Y_pred = classif.kmeans_une_methode(
                X_ref, Y_ref, k, f_dist, MAX_ITER_KMEANS
            )
            t = taux_reconnaissance(Y_ref, Y_pred)
            taux.append(t)
        dict_dist_to_taux_kmeans[nom_dist] = taux

    plot_courbes_multi_dist(
        LISTE_KMEANS,
        dict_dist_to_taux_kmeans,
        titre=f"k-means sur {METHODE_REF}",
        xlabel="k (nombre de centres)",
    )

    # =========================================
    # C. k-NN sur la méthode de ref :
    #    Taux en fonction du ratio train/test
    # =========================================

    k_ref = 3
    taux_ratio = []
    for ratio in LISTE_RATIOS:
        N = Y_ref.shape[0]
        idx_train, idx_test = preparer_indices_train_test(N, ratio)
        _, _, t = run_knn_une_methode(
            X_ref,
            Y_ref,
            idx_train,
            idx_test,
            k_ref,
            dist_ref_func,
        )
        taux_ratio.append(t)

    plot_courbe_param_vs_taux(
        LISTE_RATIOS,
        taux_ratio,
        titre=f"k-NN sur {METHODE_REF} (k={k_ref}, dist={dist_ref_name})",
        xlabel="Ratio train/test",
        color="tab:green",
    )

    # =========================================
    # D. k-NN : comparaison des méthodes
    #    (barres, même k, même ratio, même distance)
    # =========================================

    taux_knn_methods = {}
    # mêmes indices train/test pour toutes les méthodes
    idx_train, idx_test = idx_train_ref, idx_test_ref

    for met, (X, Y) in datasets.items():
        _, _, t = run_knn_une_methode(
            X,
            Y,
            idx_train,
            idx_test,
            k_ref,
            dist_ref_func,
        )
        taux_knn_methods[met] = t

    plot_bar_taux_par_methode(
        taux_knn_methods,
        titre=f"k-NN : comparaison des méthodes (k={k_ref}, ratio={ratio_ref}, dist={dist_ref_name})",
    )

    # =========================================
    # E. k-means : comparaison des méthodes
    #    (k = nb classes de la méthode de ref)
    # =========================================

    k_classes = len(np.unique(Y_ref))
    taux_kmeans_methods = {}

    for met, (X, Y) in datasets.items():
        _, _, Y_pred = classif.kmeans_une_methode(
            X, Y, k_classes, dist_ref_func, MAX_ITER_KMEANS
        )
        t = taux_reconnaissance(Y, Y_pred)
        taux_kmeans_methods[met] = t

    plot_bar_taux_par_methode(
        taux_kmeans_methods,
        titre=f"k-means : comparaison des méthodes (k={k_classes}, dist={dist_ref_name})",
    )

    # Affiche tous les graphes à la fin
    plt.show()


if __name__ == "__main__":
    main()
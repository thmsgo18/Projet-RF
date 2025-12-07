"""
analyse_graphique.py

Script pour générer des graphiques interactifs à partir des fonctions déjà codées.
Menu interactif pour générer des graphiques k-NN, k-means et vote majoritaire.
"""

import numpy as np
import matplotlib.pyplot as plt

import src.lecture as lecture
import src.dataset as dataset
import src.distance as dist_mod
import src.classification as classif

from script.main import (
    taux_reconnaissance,
    rappel_precision,
    preparer_indices_train_test,
    run_knn_une_methode,
)

# =========================
#   CONFIGURATION GLOBALE
# =========================

METHODES = ["E34", "F0", "F2", "GFD", "SA"]

DISTANCES = {
    "euclidienne": dist_mod.distance_euclidienne,
    "manhattan":   dist_mod.distance_manhattan,
    "chi2":        dist_mod.distance_chi2,
}

DISTANCE_COLORS = {
    "euclidienne": "tab:blue",
    "manhattan":   "tab:red",
    "chi2":        "tab:green",
}

METHODE_COLORS = {
    "E34": "tab:blue",
    "F0":  "tab:orange",
    "F2":  "tab:green",
    "GFD": "tab:red",
    "SA":  "tab:purple",
}

MAX_ITER_KMEANS = 100


# =========================
#   FONCTIONS PLOT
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


def plot_courbes_multi_dist(x_vals, dict_dist_to_taux: dict[str, list[float]], titre: str, xlabel: str, ylabel: str = "Taux de reconnaissance"):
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


def plot_metriques_par_classe(precision: np.ndarray, rappel: np.ndarray, fscore: np.ndarray, titre: str):
    """Trace un graphique groupé montrant précision, rappel et F-score par classe."""
    plt.figure(figsize=(10, 6))
    n_classes = len(precision)
    x = np.arange(n_classes)
    width = 0.25

    plt.bar(x - width, precision, width, label='Précision', color='tab:blue', alpha=0.8)
    plt.bar(x, rappel, width, label='Rappel', color='tab:orange', alpha=0.8)
    plt.bar(x + width, fscore, width, label='F-score', color='tab:green', alpha=0.8)

    plt.xlabel('Classe')
    plt.ylabel('Score')
    plt.title(titre)
    plt.xticks(x, [f"Classe {i}" for i in range(n_classes)])
    plt.ylim(0.0, 1.0)
    plt.legend()
    plt.grid(axis="y", alpha=0.3)


def plot_metriques_moyennes(metriques_dict: dict[str, tuple], titre: str, type_algo: str):
    """Trace les métriques moyennes pour différentes configurations.
    
    Args:
        metriques_dict: Dict avec clés (nom_config) -> (precision_moy, rappel_moy, fscore_moy)
        titre: Titre du graphique
        type_algo: Type d'algorithme pour l'axe X
    """
    plt.figure(figsize=(10, 6))
    configs = list(metriques_dict.keys())
    n_configs = len(configs)
    x = np.arange(n_configs)
    width = 0.25

    precisions = [metriques_dict[c][0] for c in configs]
    rappels = [metriques_dict[c][1] for c in configs]
    fscores = [metriques_dict[c][2] for c in configs]

    plt.bar(x - width, precisions, width, label='Précision', color='tab:blue', alpha=0.8)
    plt.bar(x, rappels, width, label='Rappel', color='tab:orange', alpha=0.8)
    plt.bar(x + width, fscores, width, label='F-score', color='tab:green', alpha=0.8)

    plt.xlabel(type_algo)
    plt.ylabel('Score moyen')
    plt.title(titre)
    plt.xticks(x, configs, rotation=45 if n_configs > 5 else 0)
    plt.ylim(0.0, 1.0)
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()


# Fonction de génération :

def generer_knn_variation_k(datasets, methode, distances, liste_k, ratio=0.8):
    """Génère un graphique k-NN : taux en fonction de k pour différentes distances."""
    X, Y = datasets[methode]
    N = Y.shape[0]
    idx_train, idx_test = preparer_indices_train_test(N, ratio)
    
    dict_dist_to_taux = {}
    dict_dist_to_metriques = {}  # Pour stocker les métriques moyennes
    derniers_resultats = {}  # Pour stocker Y_test et Y_pred du dernier k
    
    for nom_dist in distances:
        f_dist = DISTANCES[nom_dist]
        taux = []
        metriques = {}  # k -> (precision_moy, rappel_moy, fscore_moy)
        
        for k in liste_k:
            Y_test, Y_pred, t = run_knn_une_methode(X, Y, idx_train, idx_test, k, f_dist)
            taux.append(t)
            
            # Calcul des métriques
            precision, rappel, fscore = rappel_precision(Y_test, Y_pred)
            metriques[k] = (precision.mean(), rappel.mean(), fscore.mean())
            
            # Sauvegarder le dernier résultat pour la matrice de confusion
            if k == liste_k[-1]:
                derniers_resultats[nom_dist] = (Y_test, Y_pred)
        
        dict_dist_to_taux[nom_dist] = taux
        dict_dist_to_metriques[nom_dist] = metriques
    
    # Graphique des taux de reconnaissance
    plot_courbes_multi_dist(
        liste_k,
        dict_dist_to_taux,
        titre=f"k-NN sur {methode} (ratio={ratio})",
        xlabel="k (nombre de voisins)",
    )
    
    # Graphique des métriques moyennes et matrice de confusion pour chaque distance
    for nom_dist in distances:
        metriques_par_k = {}
        for k in liste_k:
            metriques_par_k[f"k={k}"] = dict_dist_to_metriques[nom_dist][k]
        
        plot_metriques_moyennes(
            metriques_par_k,
            titre=f"Métriques k-NN sur {methode} - Distance {nom_dist} (ratio={ratio})",
            type_algo="Valeur de k"
        )


def generer_knn_variation_ratio(datasets, methode, distance, k, liste_ratios):
    """Génère un graphique k-NN : taux en fonction du ratio train/test."""
    X, Y = datasets[methode]
    f_dist = DISTANCES[distance]
    taux = []
    metriques_par_ratio = {}
    
    for ratio in liste_ratios:
        N = Y.shape[0]
        idx_train, idx_test = preparer_indices_train_test(N, ratio)
        Y_test, Y_pred, t = run_knn_une_methode(X, Y, idx_train, idx_test, k, f_dist)
        taux.append(t)
        
        # Calcul des métriques
        precision, rappel, fscore = rappel_precision(Y_test, Y_pred)
        metriques_par_ratio[f"{ratio:.1f}"] = (precision.mean(), rappel.mean(), fscore.mean())
    
    # Graphique du taux de reconnaissance
    plot_courbe_param_vs_taux(
        liste_ratios,
        taux,
        titre=f"k-NN sur {methode} (k={k}, dist={distance})",
        xlabel="Ratio train/test",
        color="tab:green",
    )
    
    # Graphique des métriques moyennes
    plot_metriques_moyennes(
        metriques_par_ratio,
        titre=f"Métriques k-NN sur {methode} (k={k}, dist={distance})",
        type_algo="Ratio train/test"
    )


def generer_knn_comparaison_methodes(datasets, distance, k, ratio=0.8):
    """Génère un graphique k-NN : comparaison entre méthodes."""
    f_dist = DISTANCES[distance]
    taux_par_methode = {}
    metriques_par_methode = {}
    
    for methode, (X, Y) in datasets.items():
        N = Y.shape[0]
        idx_train, idx_test = preparer_indices_train_test(N, ratio)
        Y_test, Y_pred, t = run_knn_une_methode(X, Y, idx_train, idx_test, k, f_dist)
        taux_par_methode[methode] = t
        
        # Calcul des métriques
        precision, rappel, fscore = rappel_precision(Y_test, Y_pred)
        metriques_par_methode[methode] = (precision.mean(), rappel.mean(), fscore.mean())
    
    # Graphique du taux de reconnaissance
    plot_bar_taux_par_methode(
        taux_par_methode,
        titre=f"k-NN : comparaison des méthodes (k={k}, ratio={ratio}, dist={distance})",
    )
    
    # Graphique des métriques moyennes
    plot_metriques_moyennes(
        metriques_par_methode,
        titre=f"Métriques k-NN : comparaison des méthodes (k={k}, ratio={ratio}, dist={distance})",
        type_algo="Méthode"
    )


def generer_kmeans_variation_k(datasets, methode, distances, liste_k):
    """Génère un graphique k-means : taux en fonction de k pour différentes distances."""
    X, Y = datasets[methode]
    
    dict_dist_to_taux = {}
    dict_dist_to_metriques = {}
    
    for nom_dist in distances:
        f_dist = DISTANCES[nom_dist]
        taux = []
        metriques = {}
        
        for k in liste_k:
            _, _, Y_pred = classif.kmeans_une_methode(X, Y, k, f_dist, MAX_ITER_KMEANS)
            t = taux_reconnaissance(Y, Y_pred)
            taux.append(t)
            
            # Calcul des métriques
            precision, rappel, fscore = rappel_precision(Y, Y_pred)
            metriques[k] = (precision.mean(), rappel.mean(), fscore.mean())
        
        dict_dist_to_taux[nom_dist] = taux
        dict_dist_to_metriques[nom_dist] = metriques
    
    # Graphique des taux de reconnaissance
    plot_courbes_multi_dist(
        liste_k,
        dict_dist_to_taux,
        titre=f"k-means sur {methode}",
        xlabel="k (nombre de centres)",
    )
    
    # Graphique des métriques moyennes et matrice de confusion pour chaque distance
    for nom_dist in distances:
        metriques_par_k = {}
        for k in liste_k:
            metriques_par_k[f"k={k}"] = dict_dist_to_metriques[nom_dist][k]
        
        plot_metriques_moyennes(
            metriques_par_k,
            titre=f"Métriques k-means sur {methode} - Distance {nom_dist}",
            type_algo="Nombre de centres (k)"
        )


def generer_kmeans_comparaison_methodes(datasets, distance, k):
    """Génère un graphique k-means : comparaison entre méthodes."""
    f_dist = DISTANCES[distance]
    taux_par_methode = {}
    metriques_par_methode = {}
    
    for methode, (X, Y) in datasets.items():
        _, _, Y_pred = classif.kmeans_une_methode(X, Y, k, f_dist, MAX_ITER_KMEANS)
        t = taux_reconnaissance(Y, Y_pred)
        taux_par_methode[methode] = t
        
        # Calcul des métriques
        precision, rappel, fscore = rappel_precision(Y, Y_pred)
        metriques_par_methode[methode] = (precision.mean(), rappel.mean(), fscore.mean())
    
    # Graphique du taux de reconnaissance
    plot_bar_taux_par_methode(
        taux_par_methode,
        titre=f"k-means : comparaison des méthodes (k={k}, dist={distance})",
    )
    
    # Graphique des métriques moyennes
    plot_metriques_moyennes(
        metriques_par_methode,
        titre=f"Métriques k-means : comparaison des méthodes (k={k}, dist={distance})",
        type_algo="Méthode"
    )
    
    # Matrices de confusion pour chaque méthode


def generer_vote_majoritaire(datasets, distances, liste_k, ratio=0.8):
    """Génère un graphique avec vote majoritaire entre plusieurs méthodes."""
    taux_par_dist = {}
    metriques_par_dist = {}
    
    for nom_dist in distances:
        f_dist = DISTANCES[nom_dist]
        taux = []
        metriques = {}
        
        for k in liste_k:
            # Pour chaque méthode, obtenir les prédictions
            predictions_par_methode = []
            Y_ref = np.array([])  # Initialisation avec un array vide
            
            for i, (methode, (X, Y)) in enumerate(datasets.items()):
                N = Y.shape[0]
                idx_train, idx_test = preparer_indices_train_test(N, ratio)
                _, Y_pred, _ = run_knn_une_methode(X, Y, idx_train, idx_test, k, f_dist)
                predictions_par_methode.append(Y_pred)
                if i == 0:
                    Y_ref = Y[idx_test]
            
            # Vote majoritaire
            predictions_array = np.array(predictions_par_methode)
            Y_vote = np.array([
                np.bincount(predictions_array[:, i]).argmax()
                for i in range(predictions_array.shape[1])
            ])
            
            t = taux_reconnaissance(Y_ref, Y_vote)
            taux.append(t)
            
            # Calcul des métriques
            precision, rappel, fscore = rappel_precision(Y_ref, Y_vote)
            metriques[k] = (precision.mean(), rappel.mean(), fscore.mean())
        
        taux_par_dist[nom_dist] = taux
        metriques_par_dist[nom_dist] = metriques
    
    # Graphique des taux de reconnaissance
    plot_courbes_multi_dist(
        liste_k,
        taux_par_dist,
        titre=f"Vote majoritaire (toutes méthodes, ratio={ratio})",
        xlabel="k (nombre de voisins)",
    )
    
    # Graphique des métriques moyennes pour chaque distance
    for nom_dist in distances:
        metriques_par_k = {}
        for k in liste_k:
            metriques_par_k[f"k={k}"] = metriques_par_dist[nom_dist][k]
        
        plot_metriques_moyennes(
            metriques_par_k,
            titre=f"Métriques Vote majoritaire - Distance {nom_dist} (ratio={ratio})",
            type_algo="Valeur de k"
        )


# =========================
#   MENU INTERACTIF
# =========================

def afficher_menu_principal():
    """Affiche le menu principal."""
    print("\n" + "="*60)
    print("GÉNÉRATEUR DE GRAPHIQUES - ANALYSE RF")
    print("="*60)
    print("1. k-NN : Variation de k")
    print("2. k-NN : Variation du ratio train/test")
    print("3. k-NN : Comparaison des méthodes")
    print("4. k-means : Variation de k")
    print("5. k-means : Comparaison des méthodes")
    print("6. Vote majoritaire")
    print("0. Quitter")
    print("="*60)


def saisir_liste_entiers(prompt, default=None):
    """Demande une liste d'entiers séparés par des virgules."""
    while True:
        try:
            valeurs = input(prompt)
            if valeurs.strip() == "" and default is not None:
                return default
            liste = [int(x.strip()) for x in valeurs.split(",")]
            return liste
        except ValueError:
            print("Erreur : veuillez entrer des nombres séparés par des virgules.")


def saisir_liste_floats(prompt, default=None):
    """Demande une liste de floats séparés par des virgules."""
    while True:
        try:
            valeurs = input(prompt)
            if valeurs.strip() == "" and default is not None:
                return default
            liste = [float(x.strip()) for x in valeurs.split(",")]
            return liste
        except ValueError:
            print("Erreur : veuillez entrer des nombres décimaux séparés par des virgules.")


def choisir_methode():
    """Permet de choisir une méthode."""
    print("\nMéthodes disponibles :")
    for i, m in enumerate(METHODES, 1):
        print(f"{i}. {m}")
    
    while True:
        try:
            choix = int(input("Choisissez une méthode : "))
            if 1 <= choix <= len(METHODES):
                return METHODES[choix - 1]
            print(f"Veuillez entrer un nombre entre 1 et {len(METHODES)}.")
        except ValueError:
            print("Entrée invalide.")


def choisir_distances():
    """Permet de choisir une ou plusieurs distances."""
    print("\nDistances disponibles :")
    for i, d in enumerate(DISTANCES.keys(), 1):
        print(f"{i}. {d}")
    
    while True:
        try:
            choix = input("Choisissez les distances (ex: 1,2,3 ou 1) : ")
            indices = [int(x.strip()) for x in choix.split(",")]
            distances_list = list(DISTANCES.keys())
            selected = [distances_list[i-1] for i in indices if 1 <= i <= len(distances_list)]
            if selected:
                return selected
            print("Veuillez choisir au moins une distance valide.")
        except (ValueError, IndexError):
            print("Entrée invalide.")


def choisir_distance():
    """Permet de choisir une distance."""
    distances = choisir_distances()
    return distances[0]


def menu_interactif(datasets):
    """Menu interactif pour générer les graphiques."""
    while True:
        afficher_menu_principal()
        choix = input("Votre choix : ")
        
        if choix == "0":
            print("Au revoir !")
            break
        
        elif choix == "1":  # k-NN : Variation de k
            methode = choisir_methode()
            distances = choisir_distances()
            liste_k = saisir_liste_entiers("Liste des valeurs de k [défaut: 1,3,5,7,9] : ", default=[1, 3, 5, 7, 9])
            ratio_input = input("Ratio train/test [défaut: 0.8] : ")
            ratio = float(ratio_input) if ratio_input.strip() else 0.8
            
            generer_knn_variation_k(datasets, methode, distances, liste_k, ratio)
            plt.show()
        
        elif choix == "2":  # k-NN : Variation du ratio
            methode = choisir_methode()
            distance = choisir_distance()
            k_input = input("Valeur de k [défaut: 3] : ")
            k = int(k_input) if k_input.strip() else 3
            liste_ratios = saisir_liste_floats("Liste des ratios [défaut: 0.5,0.6,0.7,0.8] : ", default=[0.5, 0.6, 0.7, 0.8])
            
            generer_knn_variation_ratio(datasets, methode, distance, k, liste_ratios)
            plt.show()
        
        elif choix == "3":  # k-NN : Comparaison méthodes
            distance = choisir_distance()
            k_input = input("Valeur de k [défaut: 3] : ")
            k = int(k_input) if k_input.strip() else 3
            ratio_input = input("Ratio train/test [défaut: 0.8] : ")
            ratio = float(ratio_input) if ratio_input.strip() else 0.8
            
            generer_knn_comparaison_methodes(datasets, distance, k, ratio)
            plt.show()
        
        elif choix == "4":  # k-means : Variation de k
            methode = choisir_methode()
            distances = choisir_distances()
            liste_k = saisir_liste_entiers("Liste des valeurs de k [défaut: 2,4,6,8,10] : ", default=[2, 4, 6, 8, 10])
            
            generer_kmeans_variation_k(datasets, methode, distances, liste_k)
            plt.show()
        
        elif choix == "5":  # k-means : Comparaison méthodes
            distance = choisir_distance()
            k_input = input("Nombre de centres (k) [défaut: 9] : ")
            k = int(k_input) if k_input.strip() else 9
            
            generer_kmeans_comparaison_methodes(datasets, distance, k)
            plt.show()
        
        elif choix == "6":  # Vote majoritaire
            distances = choisir_distances()
            liste_k = saisir_liste_entiers("Liste des valeurs de k [défaut: 1,3,5,7,9] : ", default=[1, 3, 5, 7, 9])
            ratio_input = input("Ratio train/test [défaut: 0.8] : ")
            ratio = float(ratio_input) if ratio_input.strip() else 0.8
            
            generer_vote_majoritaire(datasets, distances, liste_k, ratio)
            plt.show()
        
        else:
            print("Choix invalide. Veuillez réessayer.")


# =========================
#   MAIN
# =========================

def main():
    """Charge les données et lance le menu interactif."""
    data = lecture.load_data()
    datasets = {}
    for met in METHODES:
        X, Y = dataset.get_dataset(data, met)
        datasets[met] = (X, Y)

    menu_interactif(datasets)


if __name__ == "__main__":
    main()

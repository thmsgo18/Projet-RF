"""
Script de test pour la fonction plot_precision_rappel_kmeans_classes
"""

import sys
sys.path.append('.')

import matplotlib.pyplot as plt
from script.analyse_graphique import (
    plot_precision_rappel_kmeans_classes,
    DISTANCES,
    MAX_ITER_KMEANS
)
import src.lecture as lecture
import src.dataset as dataset
import src.distance as dist_mod

def test_precision_rappel_kmeans():
    """Test de la courbe précision-rappel pour k-means sur E34."""
    print("Chargement des données...")
    data = lecture.load_data()
    
    print("Extraction du dataset E34...")
    X, Y = dataset.get_dataset(data, "E34")
    
    print(f"Nombre d'échantillons : {X.shape[0]}")
    print(f"Dimension des vecteurs : {X.shape[1]}")
    print(f"Classes présentes : {sorted(set(Y))}")
    
    print("\nGénération de la courbe précision-rappel avec k-means (k=10)...")
    plot_precision_rappel_kmeans_classes(
        methode="E34",
        X=X,
        Y=Y,
        k=10,
        distance_func=dist_mod.distance_euclidienne,
        max_iter=MAX_ITER_KMEANS,
        ratio=0.8
    )
    
    print("Affichage du graphique...")
    plt.show()
    print("Terminé !")

if __name__ == "__main__":
    test_precision_rappel_kmeans()

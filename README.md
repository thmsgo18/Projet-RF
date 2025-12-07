# 🎯 Projet Reconnaissance des Formes

**Master 1 Informatique – Année 2025/2026**

Projet d'évaluation et de comparaison de différents descripteurs d'images (E34, F0, F2, GFD, SA) avec plusieurs algorithmes de classification supervisés et non supervisés.

---

## À propos

Ce projet implémente une chaîne complète de **reconnaissance de formes** permettant de :
- Charger et traiter des données provenant de la base d'images **Bdshape**
- Extraire différents descripteurs de caractéristiques
- Entraîner et tester plusieurs classifieurs
- Évaluer les performances avec diverses métriques
- Comparer les résultats entre méthodes

Le système est entièrement **interactif** et s'exécute via un menu en ligne de commande.

---

## Fonctionnalités

- **Classification supervisée** avec k-NN et vote majoritaire
- **Classification non supervisée** avec k-means
- **Support de 5 descripteurs** : E34, F0, F2, GFD, SA
- **4 métriques de distance** : Euclidienne, Manhattan, Chi-2, Minkowski
- **Évaluation complète** : taux de reconnaissance, précision, rappel, F-score, matrice de confusion
- **Séparation train/test** configurable
- **Analyse graphique** des résultats
- **Tests unitaires** pour validation du code

---

## 📁 Structure du projet

```
code projet RF/
│
├── README.md                      # Documentation du projet
│
├── Bdshape/                       # Base de données d'images
│   ├── E34/                       # Descripteur E34
│   ├── F0/                        # Descripteur F0
│   ├── F2/                        # Descripteur F2
│   ├── GFD/                       # Descripteur GFD
│   ├── PGM/                       # Images PGM
│   └── SA/                        # Descripteur SA
│
├── script/                        # Scripts d'exécution
│   ├── main.py                    # Point d'entrée principal
│   └── analyse_graphique.py       # Visualisation des résultats
│
├── src/                           # Code source principal
│   ├── __init__.py
│   ├── lecture.py                 # Chargement des données
│   ├── dataset.py                 # Manipulation des datasets
│   ├── distance.py                # Fonctions de distance
│   └── classification.py          # Algorithmes de classification
│
└── test/                          # Tests unitaires
    ├── __init__.py
    ├── test_lecture.py
    ├── test_dataset.py
    ├── test_distance.py
    └── test_classification.py
```

### Rôle des modules

| Module | Description |
|--------|-------------|
| `lecture.py` | Parse les noms de fichiers et charge les vecteurs de caractéristiques dans un dictionnaire structuré |
| `dataset.py` | Extrait les données par descripteur et sépare en ensembles train/test |
| `distance.py` | Implémente les métriques de distance (Euclidienne, Manhattan, Chi-2, Minkowski) |
| `classification.py` | Algorithmes k-NN, k-means et vote majoritaire |
| `main.py` | Interface utilisateur et orchestration des expériences |
| `analyse_graphique.py` | Génération de graphiques et visualisations |

---

## Installation

### Prérequis

- Python 3.8+
- pip

### Installation des dépendances

```bash
# Installer les packages requis
pip install numpy matplotlib
```

---

## Utilisation

### Lancement du programme

```bash
python -m script.main
```

### Menu interactif

```
==============================================
   MENU PRINCIPAL - RECONNAISSANCE DES FORMES
==============================================

1. Classification k-NN (toutes les méthodes)
2. Clustering k-means (k personnalisé)
3. Clustering k-means (k = nombre de classes)
4. Vote majoritaire
5. Analyse graphique des résultats
6. Tests unitaires
0. Quitter

Votre choix : _
```

### Options disponibles

#### 1 **Classification k-NN**
Exécute l'algorithme k-NN sur tous les descripteurs (E34, F0, F2, GFD, SA) et affiche :
- Taux de reconnaissance par descripteur
- Matrice de confusion
- Précision, rappel et F-score par classe
- Comparaison des performances

#### 2 **K-means avec k personnalisé**
Permet de spécifier le nombre de clusters souhaité et applique l'algorithme k-means sur chaque descripteur.

#### 3 **K-means avec k = nombre de classes**
Lance k-means avec un nombre de clusters égal au nombre de classes réelles pour évaluer la correspondance clusters/classes.

#### 4 **Vote majoritaire**
Combine les prédictions k-NN de tous les descripteurs par vote majoritaire pour améliorer la performance globale.

#### 5 **Analyse graphique**
Génère des visualisations (courbes, histogrammes, heatmaps) pour comparer les résultats.

#### 6 **Tests unitaires**
Exécute la suite de tests pour valider le bon fonctionnement du code.

---

## Méthodes de reconnaissance des formes

Le projet utilise 5 métodes de reconnaissance des formes extraits de la base **Bdshape** :

| Descripteur | Description | Format |
|-------------|-------------|--------|
| **E34** | Descripteur de contour à 34 dimensions | `.E34` |
| **F0** | Descripteur de Fourier (ordre 0) | `.F0` |
| **F2** | Descripteur de Fourier (ordre 2) | `.F2` |
| **GFD** | Generic Fourier Descriptor | `.GFD` |
| **SA** | Shape Array | `.SA` |

Chaque fichier suit la nomenclature : `sXXnYYY.EXT`
- `XX` : numéro de classe (01-09)
- `YYY` : numéro d'échantillon (001-011)
- `EXT` : type de descripteur

---

## Algorithmes

### k-NN (k-plus-proches voisins)

Classification supervisée basée sur la distance aux k voisins les plus proches.

**Étapes :**
1. Calcul des distances entre le point test et tous les points d'entraînement
2. Sélection des k voisins les plus proches
3. Attribution de la classe majoritaire parmi ces voisins

**Fonctions disponibles :**
```python
knn_predict_un_vect(X_train, Y_train, vect, nbr_voisins, distance)
knn_predict(X_train, Y_train, X_test, nbr_voisins, distance)
```

### k-means (Nuées dynamiques)

Algorithme de clustering non supervisé qui partitionne les données en k groupes.

**Étapes :**
1. Initialisation aléatoire de k centres
2. Attribution de chaque point au centre le plus proche
3. Recalcul des centres comme moyenne des points de chaque groupe
4. Répétition jusqu'à convergence

**Fonctions disponibles :**
```python
kmeans_init_random(X, k)
kmeans_iteration(X, centres, distance)
kmeans(X, k, max_iter, distance)
```

### Vote majoritaire

Méthode d'ensemble combinant les prédictions de plusieurs classifieurs.

**Principe :**
Pour chaque échantillon, la classe finale est celle ayant reçu le plus de votes parmi tous les descripteurs.

```python
predict_vote(liste_Y_pred)
```

---

## 📊 Métriques d'évaluation

### Taux de reconnaissance
Proportion de prédictions correctes :
$$\text{Taux} = \frac{\text{Nombre de bonnes prédictions}}{\text{Nombre total de prédictions}}$$

### Précision
Pour chaque classe :
$$\text{Précision} = \frac{VP}{VP + FP}$$

### Rappel
Pour chaque classe :
$$\text{Rappel} = \frac{VP}{VP + FN}$$

### F-score
Moyenne harmonique de la précision et du rappel :
$$F = 2 \times \frac{\text{Précision} \times \text{Rappel}}{\text{Précision} + \text{Rappel}}$$

### Matrice de confusion
Tableau croisé des classes réelles vs prédites permettant d'identifier les confusions entre classes.

---

## ⚙️ Paramètres configurables

Dans `main.py`, vous pouvez modifier :

```python
# Ratio de séparation train/test (80% train, 20% test)
ratio = 0.8

# Fonction de distance utilisée
fonction_distance = distance.distance_euclidienne
# Alternatives : distance_manhattan, distance_chi2, distance_minkowski

# Nombre d'itérations max pour k-means
max_iter = 100

# Paramètre p pour la distance de Minkowski
p = 2  # p=1 → Manhattan, p=2 → Euclidienne
```

---

## 📈 Exemples de résultats

### Exemple de sortie k-NN

```
========================================
Résultats k-NN (k=3, distance euclidienne)
========================================

Descripteur E34 : 87.5%
Descripteur F0  : 82.3%
Descripteur F2  : 85.1%
Descripteur GFD : 89.2%
Descripteur SA  : 84.7%

Meilleure méthode : GFD (89.2%)

Matrice de confusion (GFD) :
       C 1  C 2  C 3  C 4  C 5  Total
C 1     18    1    0    0    0     19
C 2      0   17    2    0    0     19
C 3      0    1   18    0    0     19
...
```

### Exemple vote majoritaire

```
========================================
Vote majoritaire (5 descripteurs)
========================================

Taux de reconnaissance : 91.4%
```

---

## 🛠 Technologies

- **Python 3.x** - Langage principal
- **NumPy** - Calcul numérique et manipulation de matrices
- **Matplotlib** - Visualisation de données
- **unittest** - Framework de tests

---

## 👥 Auteurs

Projet réalisé par :
- **[@thmsgo18](https://github.com/thmsgo18)** - Thomas
- **[@20centan](https://github.com/20centan)** - Centan

Dans le cadre du cours de **Reconnaissance des Formes** - Master 1 IAD, 2025/2026

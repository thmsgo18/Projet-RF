# Projet - Reconnaissance des Formes - M1 Master Informatique – année 2025 / 2026

Ce projet a pour objectif d’évaluer plusieurs **descripteurs** (E34, F0, F2, GFD, SA) issus d’une base d’images, associés à différents **classifieurs** :

- **k-NN** (k-plus-proches voisins) – supervisé  
- **k-means** – non supervisé  
- **Vote majoritaire** – combinaison supervisée de plusieurs méthodes  

Lexécution se fait intégralement **en ligne de commande** via un menu interactif.

---

## 📁 Structure du projet

```
projet/
│
├── main.py
│
├── src/
│   ├── lecture.py
│   ├── dataset.py
│   ├── distance.py
│   └── classification.py
│
└── README.md
```

### Rôle des fichiers

- **lecture.py** : chargement du fichier dataset complet  
- **dataset.py** : extraction des sous-ensembles (E34, F0, …)  
- **distance.py** : distances (Euclidienne, Manhattan, Chi-2, Minkowski)  
- **classification.py** : k-NN, vote majoritaire, k-means  
- **main.py** : menu d’exécution et évaluation des méthodes

---

## ▶️ Lancer le projet

Dans un terminal :

```bash
python -m script.main
```

---

## Menu disponible dans `main.py`

### **1️⃣ k-NN (toutes les méthodes)**  
Effectue une classification supervisée et affiche le taux de reconnaissance.

### **2️⃣ k-means (k choisi)**  
Exécute un k-means pour chaque descripteur avec un k fourni par l'utilisateur.

### **3️⃣ k-means (k = nombre de classes)**  
Permet de tester si les clusters correspondent bien aux classes réelles.

### **4️⃣ Vote majoritaire**  
Combine les prédictions k-NN de toutes les méthodes.

---

## ⚙️ Paramètres modifiables

```python
nbr_voisins = 3
ratio = 0.8
fonction_distance = distance.distance_euclidienne
max_iter = 100
```

---

## 🧑‍💻 Auteur  
Projet réalisé par @thmsgo18 et @20centan dans le cadre du cours *Reconnaissance des Formes*.

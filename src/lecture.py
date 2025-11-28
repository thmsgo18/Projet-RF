import numpy as np
import os

NOM_DOSSIER_DATA= "Bdshape"
NOM_METHODES = ["E34", "F0", "F2", "GFD", "SA"]

data = {}

for met in NOM_METHODES :
    dossier = os.path.join(NOM_DOSSIER_DATA,met)    # Création du nom du chemin vers le fichier.

    for fichier in os.listdir(dossier):
        path = os.path.join(dossier, fichier)               # Création du nom du chemin du fichier.
        if fichier.endswith(f".{met}"):
            parties = fichier.split('n')                    # Séparation de la classe et de l'échantillon.
            classe = int(parties[0][1:3])                   # La classe.
            echantillon = int(parties[1].split(f".")[0])    # L'échantillon.
            if met not in data:             # Si la méthode n'est pas encore dans le dico
                data[met] = {}              # Ajout de la méthode au dico
                print(f"Ajout de la class {met}") # Vérification visuelle de l'ajout
            if classe not in data[met]:     # Si la classe n'est pas encore dans le dico de la méthode
                data[met][classe] = {}      # Ajout de la classe au dico de la méthode.
            data[met][classe][echantillon] = "vect" # Ajout d'une valeur de base.

            try:
                vect = np.loadtxt(path, dtype=np.float32)
                if vect.size == 0:
                    raise ValueError("fichier vide")
                else :
                    data[met][classe][echantillon] = vect
            except Exception as e:
                print(f"Erreur lecture {path}: {e}")
                continue  # Passage au fichier suivant

print(data["F0"][1][1])

"""
data = {
  "E34": {
    1: {1: vect, 2: vect, ...},
    2: {1: vect, ...},
    ...
  },
  "GFD": {
    1: {...},
    ...
  },
  ...
}
"""
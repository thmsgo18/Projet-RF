import numpy as np
import os
from typing import Tuple, Dict, Any, List

NOM_DOSSIER_DATA= "Bdshape"
NOM_METHODES = ["E34", "F0", "F2", "GFD", "SA"]


def parse_filename(name_file : str) -> Tuple[int, int]:
    base, ext = name_file.rsplit('.', 1)            # Séparation de la classe et de l'échantillon.
    parties = base.split('n')
    classe = int(parties[0][1:3])                   # Classe.
    echantillon = int(parties[1])                   # Échantillon.
    return (classe, echantillon)

# print(parse_filename("s01n001.E34"))

def fichier2vect(path : str) :
    try:
        vect = np.loadtxt(path, dtype=np.float32)
        if vect.size == 0:
            raise ValueError("fichier vide")
        else :
            return vect
    except Exception as e:
        print(f"Erreur lecture {path}: {e}")

# print(fichier2vect("Bdshape/E34/s01n001.E34"))

def load_data() -> Dict[str, Dict[int, Dict[int, np.ndarray]]]:
  data = {}
  for met in NOM_METHODES :
    dossier = os.path.join(NOM_DOSSIER_DATA,met)    # Création du nom du chemin vers le fichier.
    for fichier in sorted(os.listdir(dossier), key=str.lower):
      path = os.path.join(dossier, fichier)               # Création du nom du chemin du fichier.
      if fichier.endswith(f".{met}"):
          classe, echantillon = parse_filename(fichier)
          #print(classe, echantillon)
          if met not in data:             # Si la méthode n'est pas encore dans le dico
              data[met] = {}              # Ajout de la méthode au dico
              print(f"Ajout de la class {met}") # Vérification visuelle de l'ajout
          if classe not in data[met]:     # Si la classe n'est pas encore dans le dico de la méthode
              data[met][classe] = {}      # Ajout de la classe au dico de la méthode.
          data[met][classe][echantillon] = fichier2vect(path) # Ajout d'une valeur de base.
          #print(data[met][classe][echantillon])
  return data

data = load_data()
print(data)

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
"""
lecture.py

Fichier de lecture des données :
- Analyse les noms de fichiers (classe, échantillon)
- Charge les vecteurs numériques depuis les fichiers
- Organise les données dans un dictionnaire : méthode → classe → échantillon

Constantes :
- NOM_DOSSIER_DATA : Nom du dossier contenant les données.
- NOM_METHODES : Liste des méthodes utilisées pour organiser les données.

Exemple de la structure de data :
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

import numpy as np
import os
from typing import Tuple, Dict

NOM_DOSSIER_DATA= "Bdshape"
NOM_METHODES = ["E34", "F0", "F2", "GFD", "SA"]


def parse_filename(name_file : str) -> Tuple[int, int]:
  """
  Analyse un nom de fichier pour extraire la classe et l'échantillon.
  Args:
    name_file (str): Nom du fichier au format 'sXXnYYY.ext', où 'XX' est la classe, 'YYY' est l'échantillon et 'ext' l
  Returns:
    Tuple[int, int]: Un tuple contenant la classe (int) et l'échantillon (int).
  """
  base, ext = name_file.rsplit('.', 1)  # Séparation du nom et de la méthode.
  parties = base.split('n')             # Séparation de la classe et de l'échantillon.

  classe = int(parties[0][1:3])   # Classe.
  echantillon = int(parties[1])   # Échantillon.
  return (classe, echantillon)


def fichier2vect(path : str) :
    """
    Lit un fichier texte contenant des nombres et le convertit en un vecteur numpy.
    Args:
        path (str): Chemin du fichier à lire.
    Returns:
        numpy.ndarray: Vecteur contenant les données du fichier.
    Raises:
        ValueError: Si le fichier est vide.
        Exception: Pour toute autre erreur lors de la lecture du fichier.
    """
    try:
        vect = np.loadtxt(path, dtype=np.float32)
        if vect.size == 0:
            raise ValueError("fichier vide")
        else :
            return vect
    except Exception as e:
        print(f"Erreur lecture {path}: {e}")


def load_data(n_classes: int = 9) -> Dict[str, Dict[int, Dict[int, np.ndarray]]]:
    """
    Charge les données depuis des fichiers.
    Les données sont organisées dans un dictionnaire imbriqué : méthode -> classe -> échantillon.
    Args:
        n_classes (int): Nombre de classes à charger (par défaut 9 pour toutes les classes).
    Returns:
        dict: Un dictionnaire contenant les données organisées par méthode, classe et échantillon.
    """
    data = {}
    for met in NOM_METHODES :                           # Parcours de l'ensemble des méthodes.
        dossier = os.path.join(NOM_DOSSIER_DATA,met)    # Création du nom du chemin vers le dossier de la méthode.
        for fichier in sorted(os.listdir(dossier), key=str.lower):  # Parcours de l'ensemble des fichiers du dossier de la méthode.
            path = os.path.join(dossier, fichier)                   # Création du nom du chemin du fichier.
            if fichier.endswith(f".{met}"):                    # Test si l'extention du fichier est bien égale à la méthode.
                classe, echantillon = parse_filename(fichier)   # Récupération de la classe et de l'échantillon répresenté par le fichier.
                
                # Filtrage : ne charger que les fichiers des n premières classes.
                if classe > n_classes:
                    continue    # Ignore ce fichier et passe au suivant.
                
                if met not in data:             # Test si la méthode n'est pas encore dans le dico.
                    data[met] = {}              # Ajout de la méthode au dico.
                    print(f"Ajout de la méthode {met}") # Vérification visuelle de l'ajout.
                if classe not in data[met]:    # Si la classe n'est pas encore dans le dico de la méthode.
                    data[met][classe] = {}      # Ajout de la classe au dico de la méthode.
                data[met][classe][echantillon] = fichier2vect(path) # Ajout d'une valeur de base.
    return data

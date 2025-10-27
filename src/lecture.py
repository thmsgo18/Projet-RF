import numpy as np

NOM_DOSSIER_DATA= "Bdshape"
NOM_CATEGORIES = ["E34", "F0", "F2", "GFD", "SA"]

for i in NOM_CATEGORIES :
    chemin = NOM_DOSSIER_DATA + "/" + i + "/"
    fichier = chemin + "s01n001." + i
    print(fichier)
    f = open(fichier, "r")
    print(f.readline())

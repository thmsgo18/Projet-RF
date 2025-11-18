import numpy as np
import os

NOM_DOSSIER_DATA= "Bdshape"
NOM_METHODES = ["E34", "F0", "F2", "GFD", "SA"]

donnees = []

for met in NOM_METHODES :
    dossier = os.path.join(NOM_DOSSIER_DATA,met)
    for fichier in os.listdir(dossier):
        if fichier.endswith(f".{met}"):
            parties = fichier.split('n') #Car un nom est composé de sXXnXXX.met
            classe = int(parties[0][1:3]) #sXX
            echantillon = int(parties[1].split(f".")[0]) #Nyyy

    #A CONTINUER : Mettre les vecteurs dans donnees
    #Ancien sans OS
    chemin = NOM_DOSSIER_DATA + "/" + met + "/"
    fichier = chemin + "s01n001." + met
    print(fichier)
    f = open(fichier, "r")
    print(f.readline())

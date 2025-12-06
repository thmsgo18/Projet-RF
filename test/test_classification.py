from src import lecture, dataset, distance, classification
import numpy as np

def testKnn_distance_all():
    print("Data Loading")
    dict = lecture.load_data()
    matrice = dataset.get_dataset(dict,"E34")
    x = matrice[0]
    y = matrice[0][1]
    dKNN = classification.knn_distance_all(x,y,distance.distance_euclidienne)
    print("Distance KNN de la matrice x par rapport au vecteur y",dKNN)

testKnn_distance_all()

def testKnn_Kpp():
    print("Data Loading")
    dict = lecture.load_data()
    matrice = dataset.get_dataset(dict,"E34")
    x_train = matrice[0]
    y_train = matrice[1]
    vect = matrice[0][5]
    nb = 10
    dKnn_Kpp = classification.knn_kpp(x_train,y_train,vect,nb,distance.distance_euclidienne)
    print("Distance des K plus proches voisins avec KNN par rapport au vecteur: ", dKnn_Kpp)

testKnn_Kpp()

def testKnn_Predict_un_vect():
    print("Data Loading")
    dict = lecture.load_data()
    matrice = dataset.get_dataset(dict,"E34")
    x_train = matrice[0]
    y_train = matrice[1]
    vect = matrice[0][5]
    nb = 10
    prediction = classification.knn_predict_un_vect(x_train,y_train,vect,nb,distance.distance_euclidienne)
    print("Classe prédite pour le vecteur: ", prediction)

testKnn_Predict_un_vect()

def testknn_predict():
    print("Data Loading")
    dict = lecture.load_data()
    matrice = dataset.get_dataset(dict,"E34")
    x_train = matrice[0][1]
    y_train = matrice[1]
    matrice_test = dataset.get_dataset(dict,"F0")
    x_test = matrice_test[0][2]
    nb = 10
    predictions = classification.knn_predict_un_vect(x_train,y_train,x_test,nb,distance.distance_euclidienne)
    print("Classes prédites pour les vecteurs test: ", predictions)

testknn_predict()

def testInitialiserCentres():
    print("Data Loading")
    dict = lecture.load_data()
    matrice = dataset.get_dataset(dict,"E34")
    centres = classification.initialiser_centres(matrice[0],3)
    print("Initialisation des centres: ", centres)

testInitialiserCentres()

def testAssigner_clusters():
    print("Data Loading")
    dict = lecture.load_data()
    matrice = dataset.get_dataset(dict,"E34")
    x = matrice[0]
    centres = classification.initialiser_centres(matrice[0],3)
    clusters = classification.assigner_clusters(x,centres,distance.distance_euclidienne)
    print("Assignement des clusters: ",clusters)

testAssigner_clusters()

def testMaj_centres():
    print("Data Loading")
    dict = lecture.load_data()
    matrice = dataset.get_dataset(dict,"E34")
    x = matrice[0]
    centres = classification.initialiser_centres(matrice[0],3)
    clusters = classification.assigner_clusters(x,centres,distance.distance_euclidienne)
    maj = classification.maj_centres(x,clusters,3)
    print("Maj: ",maj)

testMaj_centres()

def testKmeans():
    print("Data Loading")
    dict = lecture.load_data()
    matrice = dataset.get_dataset(dict,"E34")
    x = matrice[0]
    nbcentres = 5
    kmeans = classification.kmeans(x,nbcentres,distance.distance_euclidienne)
    print("kmeans: ",kmeans)

testKmeans()

def testKmeans_une_methode():
    print("Data Loading")
    dict = lecture.load_data()
    matrice = dataset.get_dataset(dict,"E34")
    x = matrice[0]
    y = matrice[1]
    nbcentres = 5
    kmeans_single = classification.kmeans_une_methode(x,y,nbcentres,distance.distance_euclidienne)
    print("kmeans sur une méthode:",kmeans_single)

testKmeans_une_methode()

def testPredict_vote():
    print("Data Loading")
    dict = lecture.load_data()
    matrice = dataset.get_dataset(dict,"E34")
    x = matrice[0][1]
    y = matrice[1]
    x_test = matrice[0][2]
    nb = 4
    pred1 = classification.predict_method(x,y,x_test,nb,distance.distance_euclidienne)
    pred2 = classification.predict_method(x,y,x_test,nb,distance.distance_euclidienne)

    liste_pred = [pred1, pred2]
    pred_vote = classification.predict_vote(liste_pred)

    print("Predictions finales: ",pred_vote)

testPredict_vote()







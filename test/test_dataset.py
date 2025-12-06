from src import dataset, lecture

def testGet_dataset():
    dict = lecture.load_data()
    matrice = dataset.get_dataset(dict,"E34")
    print("-----Matrice des valeurs-----")
    print(matrice[0])
    print("-----Tableau des classes de chaque valeur-----")
    print(matrice[1])

testGet_dataset()

def testSplit_train_test():
    dict = lecture.load_data()
    matriceE34 = dataset.get_dataset(dict,"E34")
    matriceE34split = dataset.split_train_test(matriceE34[0],matriceE34[1])
    x_train = matriceE34split[0]
    y_train = matriceE34split[1]
    x_test = matriceE34split[2]
    y_test = matriceE34split[3]

    print("----- Division de la base de données associée à sa méthode -----")
    print("----Matrice des valeurs de la base d'entrainement ----")
    print(x_train)
    print("---- Tableau des classes associée aux valeurs de la base d'entrainement ----")
    print(y_train)
    print("----Matrice des valeurs de la base de test ----")
    print(x_test)
    print("---- Tableau des classes associée aux valeurs de la base de test ----")
    print(y_test)

testSplit_train_test()




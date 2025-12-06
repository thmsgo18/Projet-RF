import numpy as np
from src import distance, dataset, lecture

def testDistance_euclidienne():
    print("----- Test fonciton distance euclidienne -----")
    x = np.array([0.0,1.0])
    y = np.array([3.0,4.0])
    d = distance.distance_euclidienne(x,y)
    print("Distance calculée: ",d)
    
testDistance_euclidienne()

def testDistance_Manhattan():
    print("----- Test fonciton distance de manhattan -----")
    x = 3.0
    y = 5.0
    d = distance.distance_manhattan(x,y)
    print("Distance calculée: ",d)

testDistance_Manhattan()

def testDistanceMinkowski():
    print("----- Test fonciton distance de minkowski -----")
    x = np.array([0.0,1.0])
    y = np.array([3.0,4.0])
    p = 3
    d = distance.distance_minkowski(x,y,p)
    print("Distance calculée: ",d)
        
testDistanceMinkowski()
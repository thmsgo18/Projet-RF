from .lecture import parse_filename, fichier2vect, load_data

from .dataset import get_dataset, split_train_test

from .distance import (
    distance_euclidienne,
    distance_manhattan,
    distance_chi2,
    distance_minkowski
)

from .classification import (
    knn_predict,
    knn_predict_un_vect,
    kmeans,
    predict_vote,
    vote_majoritaire
)

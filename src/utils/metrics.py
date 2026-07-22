from sklearn.metrics import confusion_matrix
import numpy as np


def get_confusion_matrix(y_true, y_pred):
    return confusion_matrix(y_true, y_pred)
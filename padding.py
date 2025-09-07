import numpy as np

def padding(p):
    p_adjusted = np.zeros(195)
    p_adjusted[:len(p)] = p  # Copier les valeurs existantes
    return p_adjusted

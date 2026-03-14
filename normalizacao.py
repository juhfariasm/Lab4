import numpy as np

def layer_norm(X, eps=1e-6):
    media = np.mean(X, axis=-1, keepdims=True)
    variancia = np.var(X, axis=-1, keepdims=True)
    return (X - media) / np.sqrt(variancia + eps)

def add_norm(x, saida_subcamada):
    return layer_norm(x + saida_subcamada)
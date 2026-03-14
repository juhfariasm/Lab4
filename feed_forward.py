import numpy as np

def relu(x):
    return np.maximum(0, x)

def feed_forward(X, W1, b1, W2, b2):
    meio = X @ W1 + b1
    meio = relu(meio)
    saida = meio @ W2 + b2
    return saida
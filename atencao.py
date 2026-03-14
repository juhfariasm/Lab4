import numpy as np

def softmax(x):
    exp = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp / np.sum(exp, axis=-1, keepdims=True)

def attention_escalonado(Q, K, V, mascara=None):
    dk = K.shape[-1]
    scores = Q @ K.transpose(0, 2, 1)
    scores = scores / np.sqrt(dk)
    if mascara is not None:
        scores = scores + mascara
    pesos = softmax(scores)
    saida = pesos @ V
    return saida, pesos

def self_attention(X, Wq, Wk, Wv, mascara=None):
    Q = X @ Wq
    K = X @ Wk
    V = X @ Wv
    saida, pesos = attention_escalonado(Q, K, V, mascara)
    return saida, pesos

def cross_attention(entrada_decoder, memoria_encoder, Wq, Wk, Wv):
    Q = entrada_decoder @ Wq
    K = memoria_encoder @ Wk
    V = memoria_encoder @ Wv
    saida, pesos = attention_escalonado(Q, K, V)
    return saida, pesos

def criar_mascara_causal(tamanho_seq):
    mascara = np.triu(
        np.full((tamanho_seq, tamanho_seq), -np.inf),
        k=1
    )
    mascara[mascara != -np.inf] = 0
    return mascara.reshape(1, tamanho_seq, tamanho_seq)
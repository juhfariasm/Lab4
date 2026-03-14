import numpy as np
from atencao import self_attention, cross_attention, criar_mascara_causal, softmax
from normalizacao import add_norm
from feed_forward import feed_forward

def bloco_decoder(Y, Z, pesos):
    (
        Wq_self, Wk_self, Wv_self,
        Wq_cross, Wk_cross, Wv_cross,
        W1, b1, W2, b2
    ) = pesos
    tamanho_seq = Y.shape[1]
    mascara = criar_mascara_causal(tamanho_seq)
    saida_self, _ = self_attention(Y, Wq_self, Wk_self, Wv_self, mascara)
    y1 = add_norm(Y, saida_self)
    saida_cross, _ = cross_attention(y1, Z, Wq_cross, Wk_cross, Wv_cross)
    y2 = add_norm(y1, saida_cross)
    saida_ffn = feed_forward(y2, W1, b1, W2, b2)
    y3 = add_norm(y2, saida_ffn)
    return y3

def decoder_completo(Y, Z, lista_pesos_decoder):
    saida = Y
    for pesos in lista_pesos_decoder:
        saida = bloco_decoder(saida, Z, pesos)
    return saida

def projetar_vocabulario(saida_decoder, W_vocab, b_vocab):
    logits = saida_decoder @ W_vocab + b_vocab
    probs = softmax(logits)
    return logits, probs
from atencao import self_attention
from normalizacao import add_norm
from feed_forward import feed_forward

def bloco_encoder(X, pesos):
    Wq, Wk, Wv, W1, b1, W2, b2 = pesos
    saida_att, _ = self_attention(X, Wq, Wk, Wv)
    x1 = add_norm(X, saida_att)
    saida_ffn = feed_forward(x1, W1, b1, W2, b2)
    x2 = add_norm(x1, saida_ffn)
    return x2

def encoder_completo(X, lista_pesos_encoder):
    saida = X
    for pesos in lista_pesos_encoder:
        saida = bloco_encoder(saida, pesos)
    return saida
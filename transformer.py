import numpy as np
from encoder import encoder_completo
from decoder import decoder_completo, projetar_vocabulario

def inicializar_pesos_encoder(d_model, d_ff):
    Wq = np.random.randn(d_model, d_model)
    Wk = np.random.randn(d_model, d_model)
    Wv = np.random.randn(d_model, d_model)
    W1 = np.random.randn(d_model, d_ff)
    b1 = np.zeros(d_ff)
    W2 = np.random.randn(d_ff, d_model)
    b2 = np.zeros(d_model)
    return (Wq, Wk, Wv, W1, b1, W2, b2)

def inicializar_pesos_decoder(d_model, d_ff):
    Wq_self = np.random.randn(d_model, d_model)
    Wk_self = np.random.randn(d_model, d_model)
    Wv_self = np.random.randn(d_model, d_model)
    Wq_cross = np.random.randn(d_model, d_model)
    Wk_cross = np.random.randn(d_model, d_model)
    Wv_cross = np.random.randn(d_model, d_model)
    W1 = np.random.randn(d_model, d_ff)
    b1 = np.zeros(d_ff)
    W2 = np.random.randn(d_ff, d_model)
    b2 = np.zeros(d_model)
    return (
        Wq_self, Wk_self, Wv_self,
        Wq_cross, Wk_cross, Wv_cross,
        W1, b1, W2, b2
    )

class TransformerSimples:
    def __init__(self, d_model, d_ff, num_camadas, tamanho_vocab):
        self.d_model = d_model
        self.d_ff = d_ff
        self.num_camadas = num_camadas
        self.tamanho_vocab = tamanho_vocab
        self.lista_pesos_encoder = [
            inicializar_pesos_encoder(d_model, d_ff)
            for _ in range(num_camadas)
        ]
        self.lista_pesos_decoder = [
            inicializar_pesos_decoder(d_model, d_ff)
            for _ in range(num_camadas)
        ]
        self.W_vocab = np.random.randn(d_model, tamanho_vocab)
        self.b_vocab = np.zeros(tamanho_vocab)

    def encoder(self, X):
        return encoder_completo(X, self.lista_pesos_encoder)

    def decoder(self, Y, Z):
        return decoder_completo(Y, Z, self.lista_pesos_decoder)

    def forward(self, X, Y):
        Z = self.encoder(X)
        saida_decoder = self.decoder(Y, Z)
        logits, probs = projetar_vocabulario(saida_decoder, self.W_vocab, self.b_vocab)
        return Z, saida_decoder, logits, probs
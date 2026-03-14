import numpy as np

def criar_vocabulario():
    vocab = {
        "<START>": 0,
        "<EOS>": 1,
        "Thinking": 2,
        "Machines": 3,
        "Maquinas": 4,
        "Pensantes": 5
    }
    id_para_palavra = {indice: palavra for palavra, indice in vocab.items()}
    return vocab, id_para_palavra

def frase_para_ids(frase, vocab):
    palavras = frase.split()
    return [vocab[palavra] for palavra in palavras]

def criar_embeddings(tamanho_vocab, d_model):
    return np.random.randn(tamanho_vocab, d_model)

def montar_entrada(ids, tabela_embeddings):
    emb = tabela_embeddings[ids]
    return emb.reshape(1, len(ids), emb.shape[1])

def proximo_id(prev_probs):
    ultimo_token_probs = prev_probs[0, -1]
    return int(np.argmax(ultimo_token_probs))
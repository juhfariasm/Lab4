import numpy as np
from dados import (
    criar_vocabulario,
    frase_para_ids,
    criar_embeddings,
    montar_entrada,
    proximo_id
)
from transformer import TransformerSimples

def main():
    np.random.seed(42)
    d_model = 64
    d_ff = 128
    num_camadas = 2
    vocab, id_para_palavra = criar_vocabulario()
    tamanho_vocab = len(vocab)
    tabela_embeddings = criar_embeddings(tamanho_vocab, d_model)
    frase_entrada = "Thinking Machines"
    ids_encoder = frase_para_ids(frase_entrada, vocab)
    entrada_encoder = montar_entrada(ids_encoder, tabela_embeddings)
    modelo = TransformerSimples(
        d_model=d_model,
        d_ff=d_ff,
        num_camadas=num_camadas,
        tamanho_vocab=tamanho_vocab
    )
    memoria_encoder = modelo.encoder(entrada_encoder)
    ids_decoder = [vocab["<START>"]]
    max_passos = 10
    print("Frase de entrada do encoder:")
    print(frase_entrada)
    print("\nIniciando geração autoregressiva...\n")
    for passo in range(max_passos):
        entrada_decoder = montar_entrada(ids_decoder, tabela_embeddings)
        saida_decoder = modelo.decoder(entrada_decoder, memoria_encoder)
        logits = saida_decoder @ modelo.W_vocab + modelo.b_vocab
        exp = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        probs = exp / np.sum(exp, axis=-1, keepdims=True)
        novo_id = proximo_id(probs)
        ids_decoder.append(novo_id)
        palavra_gerada = id_para_palavra[novo_id]
        print(f"Passo {passo + 1}: {palavra_gerada}")
        if palavra_gerada == "<EOS>":
            break
    tokens_finais = [id_para_palavra[i] for i in ids_decoder]
    print("\nSequência final gerada:")
    print(" ".join(tokens_finais))

if __name__ == "__main__":
    main()
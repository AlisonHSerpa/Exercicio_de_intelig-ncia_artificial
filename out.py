def salvar_em_txt(texto, nome_arquivo="saida.txt"):
    with open(nome_arquivo, "a", encoding="utf-8") as arquivo:
        arquivo.write(texto + "\n")

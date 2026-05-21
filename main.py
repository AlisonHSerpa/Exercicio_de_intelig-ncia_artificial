from perceptron import perceptron
from out import salvar_em_txt

def main():

    #tabela de treinamento
    dados = [
        [0, 0, 0],
        [0, 1, 0],
        [1, 0, 1],
        [1, 1, 1]
    ]

    #cria o perceptron
    p = perceptron(
        curva_de_aprendizado=0.1,
        iteracoes=2,
        data=dados
    )

    #treina o perceptron
    p.treinar()

    #mostra os pesos finais
    pesos, bias = p.mostrar_pesos()

    #mostra os pesos e o bias finais
    string = f"Pesos finais: {pesos}"
    salvar_em_txt(string)
    print(string)

    string = f"Bias final: {bias}"
    salvar_em_txt(string)
    print(string)

    #testa as previsoes
    print("\nTestes:")

    for linha in dados:
        x = linha[:-1]
        y = linha[-1]

        previsao = p.prever_exemplo(x)

        #mostra a entrada, o valor esperado e o valor previsto
        string = f"Entrada: {x} -> Esperado: {y} | Previsto: {previsao}"
        salvar_em_txt(string)
        print(string)


if __name__ == "__main__":
    main()
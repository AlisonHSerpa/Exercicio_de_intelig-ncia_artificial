
<h1 align="center"> Perceptron em Python </h1>

Implementação simples de um Perceptron feita em Python para a disciplina de Inteligência Artificial.
O projeto implementa o treinamento de um perceptron manualmente, sem utilizar bibliotecas de machine learning.

## Funcionalidades

- Treinamento do perceptron
- Atualização de pesos e bias
- Predição de exemplos
- Validação básica dos dados
- Salvamento de resultados em arquivo `.txt`

## Estrutura

- `perceptron.py`  
  Classe principal do perceptron.

- `main.py`  
  Arquivo responsável pelos testes e treinamento.

- `out.py`  
  Função utilizada para salvar resultados em um arquivo texto.

## Dados utilizados

Os dados de treinamento utilizados no teste foram:

```
0 0 0
0 1 0
1 0 1
1 1 1
````

Onde:

* os dois primeiros valores representam as entradas
* o último valor representa a saída esperada

## Como executar

No terminal:

```bash
python main.py
```

## Saida esperada do programa

```
Pesos finais: [0.1, 0.0]
Bias final: 0

Entrada: [0, 0] -> Esperado: 0 | Previsto: 0
Entrada: [0, 1] -> Esperado: 0 | Previsto: 0
Entrada: [1, 0] -> Esperado: 1 | Previsto: 1
Entrada: [1, 1] -> Esperado: 1 | Previsto: 1
```

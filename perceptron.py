class perceptron:
    def __init__(self, curva_de_aprendizado:float, iteracoes:int, pesos:list=None, data:list=None, bias:int=None):
        self.check_values(curva_de_aprendizado, iteracoes, data, pesos);

        self.curva_de_aprendizado = curva_de_aprendizado
        self.iteracoes = iteracoes
        self.data = data
        self.pesos = self.define_pesos(pesos);
        self.X0 = 1
        self.bias = bias if bias is not None else 0

    #metodo para verificar se os valores passados para o construtor sao validos
    def check_values(self, curva_de_aprendizado, iteracoes, data, pesos):
        if curva_de_aprendizado <= 0 or curva_de_aprendizado > 1:
            raise ValueError("A curva de aprendizado deve ser um valor entre 0 e 1.")
        if iteracoes <= 0:
            raise ValueError("O numero de iteracoes deve ser um valor positivo.")
        if data is None or len(data) == 0:
            raise ValueError("Os dados de treinamento nao podem ser nulos ou vazios.")
        if pesos is not None and len(pesos) != len(data[0]) - 1:
            raise ValueError("O numero de pesos deve ser igual ao numero de caracteristicas dos dados de treinamento.")
        if not self.is_matrix(data):
            raise ValueError("Os dados de treinamento devem ser uma matriz (lista de listas).")

    #metodo para verificar se os dados sao uma matriz
    def is_matrix(self, data):
        return (
            isinstance(data, list)
            and all(isinstance(linha, list) for linha in data)
        )

    #metodo para definir os pesos, se nao for passado nenhum peso, ele inicializa com 0
    def define_pesos(self, pesos):
        if pesos is None:
            return [0 for _ in range(len(self.data[0]) - 1)]
        else:
            return pesos

    #metodo para arredondar a saida da predição para 0 ou 1
    def arredondar(self, x):
        return 1 if x > 0 else 0
    
    #metodo que recebe um exemplo para fazer Sout = bias * x0 + peso2 * x1 + ... + pesoN * xN
    def prever_exemplo (self, data_point:list):
        linear_output = sum(p * x for p, x in zip(self.pesos, data_point)) + (self.bias*self.X0)
        y_pred = self.arredondar(linear_output)
        return y_pred
    
    def mudar_pesos(self, x, erro):
        for i in range(len(self.pesos)):
            self.pesos[i] += self.curva_de_aprendizado * erro * x[i]
        self.bias += self.curva_de_aprendizado * erro * self.X0
    
    def treinar(self):
        for _ in range(self.iteracoes):
            for data_point in self.data:
                x = data_point[:-1]  # Características
                y = data_point[-1]   # Rótulo
                y_pred = self.prever_exemplo(x)
                erro = y - y_pred
                
                if erro != 0:
                    self.mudar_pesos(x, erro)

    def mostrar_pesos(self):
        return self.pesos, self.bias

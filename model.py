from keras.models import Sequential
from keras.layers import (
    LSTM,#Long Short-Term Memory
    Dense, #Camada densa, totalmente conectada
    Dropout, #Camada de regularização para evitar overfitting
    Bidirectional #Camada que processa a sequência em ambas as direções
)

# Função para construir o modelo de rede neural, utilizando camadas LSTM e Bidirectional para previsão de séries temporais.
def build_model():

    model = Sequential()

    model.add(
        Bidirectional(
            LSTM(64, return_sequences=True),
            input_shape=(60,1)
        )
    )

    model.add(Dropout(0.2))

    model.add(
        Bidirectional(
            LSTM(64)
        )
    )

    model.add(Dropout(0.2))

    model.add(Dense(32))
    model.add(Dense(1))

    model.compile(
        optimizer='adam',
        loss='mse',
        metrics=['mae']
    )

    return model
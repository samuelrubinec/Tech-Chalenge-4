import os
import json
import joblib
import yfinance as yf
import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)

try:
    from tensorflow.keras.callbacks import (  # type: ignore
        EarlyStopping
    )
except ImportError:
    from keras.callbacks import (  # type: ignore
        EarlyStopping
    )

from .preprocess import create_sequences
from .model import build_model


def train_stock_model(symbol):

    print(f"Treinando modelo para {symbol}")

    df = yf.download(
        symbol,
        start="2016-01-01",
        end="2024-07-20"
    )

    df = df[['Close']]

    X, y, scaler = create_sequences(df)

    split = int(len(X)*0.8)

    X_train = X[:split]
    y_train = y[:split]

    X_test = X[split:]
    y_test = y[split:]

    model = build_model()

    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True
    )

    model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=50,
        batch_size=32,
        callbacks=[early_stop]
    )

    pred = model.predict(X_test)

    pred = scaler.inverse_transform(pred)

    real = scaler.inverse_transform(
        y_test.reshape(-1,1)
    )

    mae = mean_absolute_error(real, pred)

    rmse = np.sqrt(
        mean_squared_error(real, pred)
    )

    mape = np.mean(
        np.abs((real - pred) / real)
    )

    print("\n========== MÉTRICAS ==========")

    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"MAPE : {mape:.4f}%")

    print("==============================\n")

    os.makedirs("models", exist_ok=True)
    os.makedirs("scalers", exist_ok=True)
    os.makedirs("metrics", exist_ok=True)

    model.save(
        f"models/{symbol}.keras"
    )

    joblib.dump(
        scaler,
        f"scalers/{symbol}.pkl"
    )

    metrics_data = {
        "MAE": round(float(mae), 4),
        "RMSE": round(float(rmse), 4),
        "MAPE": round(float(mape), 4)
    }

    with open(f"metrics/{symbol}.json", "w") as f:
        json.dump(metrics_data, f, indent=2)

    print("Modelo salvo!")

    return {
        "symbol": symbol,
        "metrics": metrics_data
    }
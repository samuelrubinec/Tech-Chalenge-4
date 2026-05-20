from fastapi import FastAPI
import joblib
import yfinance as yf
import os
import json

try:
    from tensorflow.keras.models import load_model  # type: ignore
except ImportError:
    from keras.models import load_model  # type: ignore

from prometheus_fastapi_instrumentator import (
    Instrumentator
)

from Src.train import train_stock_model

app = FastAPI(
    title="Previsão de Preços de Ações",
    version="3.0"
)

Instrumentator().instrument(app).expose(app)

@app.get("/")
def home():

    return {
        "message":"API online"
    }

@app.get("/train/{symbol}")
def train(symbol: str):

    try:

        train_stock_model(symbol)

        return {
            "status":"modelo treinado",
            "symbol":symbol
        }

    except Exception as e:

        return {
            "erro":str(e)
        }

@app.get("/predict/{symbol}")
def predict(symbol: str):

    try:

        model_path = f"models/{symbol}.keras"
        scaler_path = f"scalers/{symbol}.pkl"
        metrics_path = f"metrics/{symbol}.json"

        if not os.path.exists(model_path):

            return {
                "erro":"Modelo não treinado"
            }

        model = load_model(model_path)

        scaler = joblib.load(
            scaler_path
        )

        metrics = {}
        if os.path.exists(metrics_path):
            with open(metrics_path, "r") as f:
                metrics = json.load(f)

        df = yf.download(
            symbol,
            period="90d"
        )

        close = df[['Close']]

        last_60 = close[-60:]

        scaled = scaler.transform(
            last_60
        )

        X = scaled.reshape(1,60,1)

        pred = model.predict(X)

        pred = scaler.inverse_transform(
            pred
        )

        return {

            "Símbolo": symbol,

            "Preço Previsto": float(pred[0][0]),

            "Métricas": metrics

        }

    except Exception as e:

        return {
            "erro":str(e)
        }

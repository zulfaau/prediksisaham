from flask import Flask, render_template, request, jsonify
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, SimpleRNN, Bidirectional, Dense

app = Flask(__name__)


# ================================
# MODEL BUILDER
# ================================
def build_model(model_name, window):
    model = Sequential()

    if model_name == "LSTM":
        model.add(LSTM(64, return_sequences=False, input_shape=(window, 1)))
    elif model_name == "GRU":
        model.add(GRU(64, return_sequences=False, input_shape=(window, 1)))
    elif model_name == "Vanilla RNN":
        model.add(SimpleRNN(64, return_sequences=False, input_shape=(window, 1)))
    elif model_name == "Bidirectional LSTM":
        model.add(Bidirectional(LSTM(64), input_shape=(window, 1)))
    else:
        raise ValueError("Model tidak dikenal")

    model.add(Dense(1))
    model.compile(optimizer="adam", loss="mse")
    return model


# ================================
# HALAMAN UTAMA
# ================================
@app.route("/")
def home():
    return render_template("saham.html")


# ================================
# API PREDIKSI SAHAM
# ================================
@app.route("/api/predict_stock", methods=["POST"])
def predict_stock_api():
    data = request.json or {}
    symbol = (data.get("symbol") or "BBCA").upper()
    model_name = data.get("model") or "LSTM"
    days = int(data.get("days") or 7)
    window = int(data.get("window") or 7)
    epochs = int(data.get("epochs") or 3)

    # safety limits
    if window < 3:
        window = 3
    if window > 30:
        window = 30
    if days < 1:
        days = 1
    if days > 30:
        days = 30
    if epochs < 1:
        epochs = 1
    if epochs > 10:
        epochs = 10

    # -----------------------
    # LOAD DATASET
    # -----------------------
    csv_path = os.path.join(os.path.dirname(__file__), "Data Historis BBCA_Test2.csv")

    if not os.path.exists(csv_path):
        return jsonify({"ok": False, "error": "Dataset tidak ditemukan!"})

    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        return jsonify({"ok": False, "error": f"Gagal membaca dataset: {e}"})

    # find close column
    close_col = None
    for c in ["Close", "close", "Harga Penutupan", "harga"]:
        if c in df.columns:
            close_col = c
            break

    if close_col is None:
        return jsonify({"ok": False, "error": "Kolom harga penutupan tidak ditemukan."})

    prices = df[close_col].dropna().values.reshape(-1, 1)
    n = len(prices)

    # need at least window + 1 data point to train once
    min_needed = window + 1
    if n < min_needed:
        return jsonify({"ok": False, "error": f"Dataset terlalu pendek: butuh minimal {min_needed} baris, tersedia {n}."})

    # -----------------------
    # NORMALISASI & PREP
    # -----------------------
    scaler = MinMaxScaler()
    prices_scaled = scaler.fit_transform(prices)

    X, y = [], []
    for i in range(window, len(prices_scaled)):
        X.append(prices_scaled[i-window:i])
        y.append(prices_scaled[i])

    X = np.array(X)             # shape (samples, window, 1)
    y = np.array(y)             # shape (samples, 1)

    # reduce memory / warn if X is empty (shouldn't be given earlier check)
    if X.size == 0 or y.size == 0:
        return jsonify({"ok": False, "error": "Tidak ada data training setelah preparasi. Coba window lebih kecil."})

    # -----------------------
    # BUILD & TRAIN MODEL
    # -----------------------
    try:
        model = build_model(model_name, window)
        model.fit(X, y, epochs=epochs, batch_size=32, verbose=0)
    except Exception as e:
        return jsonify({"ok": False, "error": f"Gagal melatih model: {e}"})

    # -----------------------
    # MULTI-STEP PREDICTION (recursive)
    # -----------------------
    last_window = prices_scaled[-window:].copy()  # shape (window, 1)
    preds_scaled = []
    inp = last_window.copy()

    for _ in range(days):
        p = model.predict(inp.reshape(1, window, 1), verbose=0)
        preds_scaled.append(float(p[0][0]))
        # slide window and append predicted
        inp = np.vstack([inp[1:], p])

    preds = scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1)).flatten().tolist()

    # -----------------------
    # PREPARE OUTPUT FOR FRONTEND
    # - actual_window: last `window` actual prices (to show history before pred)
    # - combined_pred: actual_window followed by predicted steps (used for comparison chart)
    # - labels: length window + days
    # -----------------------
    actual_window = prices[-window:].reshape(-1).tolist()
    combined_pred = actual_window + preds
    labels = [f"Hari ke-{i+1}" for i in range(window + days)]

    # Convert all numbers to regular Python floats (JSON friendly)
    actual_window = [float(x) for x in actual_window]
    combined_pred = [float(x) for x in combined_pred]
    preds = [float(x) for x in preds]

    return jsonify({
        "ok": True,
        "symbol": symbol,
        "model": model_name,
        "days": days,
        "window": window,
        "labels": labels,
        # frontend expects `actual` and `predictions` keys (it will align lengths / pad if needed)
        # we give actual = actual_window (length = window),
        # and predictions = combined_pred (length = window + days)
        "actual": actual_window,
        "predictions": combined_pred,
        "forecast_only": preds,
        "prediksi_terakhir": f"Rp {preds[-1]:,.0f}"
    })


# ================================
# RUN SERVER
# ================================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860)

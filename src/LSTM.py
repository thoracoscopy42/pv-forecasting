import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from Common import split_dataset, evaluate_forecasts_dict




device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# ============== Sliding window: to_supervised ==============

def to_supervised(data, n_input, n_out=1):
    """
    data: numpy array [T, n_features]
    zwraca:
      X: [N, n_input, n_features]
      y: [N, n_out]
    """
    X, y = [], []
    in_start = 0
    for _ in range(len(data)):
        in_end = in_start + n_input
        out_end = in_end + n_out
        if out_end < len(data):
            x_input = data[in_start:in_end, :]
            X.append(x_input)
            y.append(data[in_end:out_end, 0])  # kolumna 0 = target
        in_start += 1
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


# ============== Hiperparametry ==============

LSTM_BASELINE_HP = {
    "units": 200,
    "dense_units": 100,
    "dropout": 0.0,
    "lr": 1e-3,
    "batch_size": 2048,
    "epochs": 700,
}

LSTM_SEARCH_SPACE = {
    "units": [64, 128, 256, 512],
    "dense_units": [32, 64, 128, 256],
    "dropout": [0.0, 0.1, 0.2, 0.3],
    "lr": [1e-4, 5e-4, 1e-3, 5e-3],
    "batch_size": [256, 512, 1024, 2048],
    "epochs": [100, 200, 400, 700],
}


def sample_lstm_hparams():
    hp = {}
    for k, vals in LSTM_SEARCH_SPACE.items():
        hp[k] = random.choice(vals)
    return hp


# ============== Model ==============

class LSTMRegressor(nn.Module):
    def __init__(self, n_features, n_hidden, dense_units, dropout, n_out):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=n_hidden,
            num_layers=1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.fc1 = nn.Linear(n_hidden, dense_units)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(dense_units, n_out)

    def forward(self, x):
        # x: [batch, seq_len, n_features]
        out, (h_n, c_n) = self.lstm(x)  # out: [batch, seq_len, n_hidden]
        # bierzemy ostatni krok czasowy
        last_hidden = out[:, -1, :]     # [batch, n_hidden]
        z = self.dropout(last_hidden)
        z = self.act(self.fc1(z))
        y = self.fc2(z)                 # [batch, n_out]
        return y


# ============== Trening ==============

def train_lstm_model(train, val, n_input, hp):
    """
    train, val: numpy arrays [T, n_features]
    """
    # przygotowanie supervised
    train_x, train_y = to_supervised(train, n_input)
    val_x, val_y     = to_supervised(val,   n_input)

    n_timesteps = train_x.shape[1]
    n_features  = train_x.shape[2]
    n_outputs   = train_y.shape[1]

    # tensory
    train_x_t = torch.from_numpy(train_x).to(device)
    train_y_t = torch.from_numpy(train_y).to(device)
    val_x_t   = torch.from_numpy(val_x).to(device)
    val_y_t   = torch.from_numpy(val_y).to(device)

    train_ds = TensorDataset(train_x_t, train_y_t)
    val_ds   = TensorDataset(val_x_t, val_y_t)

    train_loader = DataLoader(train_ds, batch_size=hp["batch_size"], shuffle=False)
    val_loader   = DataLoader(val_ds,   batch_size=hp["batch_size"], shuffle=False)

    # model
    model = LSTMRegressor(
        n_features=n_features,
        n_hidden=hp["units"],
        dense_units=hp["dense_units"],
        dropout=hp["dropout"],
        n_out=n_outputs,
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=hp["lr"])

    # Early stopping ręcznie
    best_val_loss = None
    best_state_dict = None
    patience = 10
    wait = 0

    for epoch in range(hp["epochs"]):
        model.train()
        train_loss_sum = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * xb.size(0)

        train_loss = train_loss_sum / len(train_loader.dataset)

        # walidacja
        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                preds = model(xb)
                loss = criterion(preds, yb)
                val_loss_sum += loss.item() * xb.size(0)

        val_loss = val_loss_sum / len(val_loader.dataset)

        print(f"Epoch {epoch+1}/{hp['epochs']} - train_loss={train_loss:.6f}, val_loss={val_loss:.6f}")

        # early stopping logic
        if best_val_loss is None or val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state_dict = model.state_dict()
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print("Early stopping triggered.")
                break

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    return model


# ============== Forecast ==============

def forecast_lstm(model, history, n_input, n_features):
    """
    history: lista numpy arrayów [n_features]
    """
    data = np.array(history, dtype=np.float32)
    input_x = data[-n_input:, :]
    input_x = input_x.reshape(1, n_input, n_features)
    x_t = torch.from_numpy(input_x).to(device)
    model.eval()
    with torch.no_grad():
        yhat = model(x_t)  # [1, n_out]
    return yhat.cpu().numpy()[0]


def evaluate_lstm_config(train, val, n_input, hp):
    """
    Trenuje model na train, waliduje na val (walk-forward),
    zwraca model + metryki (dict).
    """
    model = train_lstm_model(train, val, n_input, hp)

    history = [x for x in train]  # lista wierszy
    predictions = []
    n_features = train.shape[1]

    for i in range(len(val)):
        yhat = forecast_lstm(model, history, n_input, n_features)
        predictions.append(yhat)
        history.append(val[i])

    predictions = np.array(predictions, dtype=np.float32)
    metrics = evaluate_forecasts_dict(val[:], predictions)

    return model, metrics


# ============== Monte Carlo ==============

def monte_carlo_lstm(train, val, n_input, n_random=3):
    configs = [("baseline", LSTM_BASELINE_HP)]
    for i in range(n_random):
        hp = sample_lstm_hparams()
        configs.append((f"random_{i+1}", hp))

    results = []
    best_model = None
    best_name = None
    best_hp = None
    best_rmse = None

    for name, hp in configs:
        print(f"\n[LSTM] Config: {name}, Hyperparameters={hp}")
        model, metrics = evaluate_lstm_config(train, val, n_input, hp)

        entry = {"config_name": name}
        entry.update(hp)
        entry.update(metrics)
        results.append(entry)

        if best_rmse is None or metrics["RMSE"] < best_rmse:
            best_rmse = metrics["RMSE"]
            best_model = model
            best_name = name
            best_hp = hp

    df = pd.DataFrame(results)
    df.to_csv("lstm_monte_carlo_results_torch.csv", index=False)
    print("\nLSTM Monte Carlo results (PyTorch):")
    print(df)
    print(f"\nBest LSTM config: {best_name}, RMSE_val={best_rmse}")
    return best_model, best_hp, df


# ============== Ewaluacja ==============

def evaluate_on_test(model, train, val, test, n_input):
    history = [x for x in list(train) + list(val)]
    predictions = []
    n_features = train.shape[1]

    for i in range(len(test)):
        yhat = forecast_lstm(model, history, n_input, n_features)
        predictions.append(yhat)
        history.append(test[i])

    predictions = np.array(predictions, dtype=np.float32)
    metrics = evaluate_forecasts_dict(test[:], predictions)
    print("\nFinal LSTM test metrics (PyTorch):", metrics)
    return metrics


# ============== main ==============

if __name__ == "__main__":
    # wczytanie danych jak w Twoim MultiStepLSTM
    dataset = pd.read_csv(
        "farma_101671_scalone.csv",
        infer_datetime_format=True,
        parse_dates=["Unnamed: 0"],
        index_col=["Unnamed: 0"],
    )

    dataset.insert(0, "Daily Energy (kWh)", dataset.pop("Daily Energy (kWh)"))
    dataset["Daily Energy (kWh)"] = dataset["Daily Energy (kWh)"].shift(-4)
    dataset = dataset.shift(4).iloc[4:-4]
    dataset = dataset[dataset["Daily Energy (kWh)"] < 300]
    dataset = dataset[dataset["Daily Energy (kWh)"] != 0]

    # numpy array
    data_values = dataset.values.astype(np.float32)

    # split train/test/val jak w Common.py
    train, test, val = split_dataset(data_values)

    n_input = 1

    # Monte Carlo: baseline + 3 losowe konfiguracje
    best_model, best_hp, df_results = monte_carlo_lstm(train, val, n_input, n_random=6)

    # Ewaluacja najlepszego modelu na teście
    test_metrics = evaluate_on_test(best_model, train, val, test, n_input)

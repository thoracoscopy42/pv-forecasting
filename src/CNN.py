import numpy as np
import pandas as pd
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from Common import *


class WindowDataset(Dataset):
    def __init__(self, X, y):
        self.X = X.astype(np.float32)
        self.y = y.astype(np.float32)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def to_supervised(data, n_input, n_out=1):
    """
    data: np.array [T, n_features]
    zwraca:
      X: [N_samples, n_input, n_features]
      y: [N_samples, n_out]
    """
    X, y = [], []
    in_start = 0
    for _ in range(len(data)):
        in_end = in_start + n_input
        out_end = in_end + n_out
        if out_end < len(data):
            X.append(data[in_start:in_end, :])
            y.append(data[in_end:out_end, 0])
        in_start += 1
    return np.array(X), np.array(y)



class CNNRegressor(nn.Module):
    def __init__(self, n_features, hp):
        super().__init__()
        n_filters = hp["n_filters"]
        kernel_size = hp["kernel_size"]
        self.n_features = n_features

        
        padding = kernel_size // 2
        layers = []
        layers.append(nn.Conv1d(n_features, n_filters,
                                kernel_size=kernel_size,
                                padding=padding))
        layers.append(nn.ReLU())
        if hp.get("n_conv_layers", 1) > 1:
            for _ in range(hp["n_conv_layers"] - 1):
                layers.append(nn.Conv1d(n_filters, n_filters,
                                        kernel_size=kernel_size,
                                        padding=padding))
                layers.append(nn.ReLU())
        self.conv = nn.Sequential(*layers)

        self.global_pool = nn.AdaptiveAvgPool1d(1)
        dense_units = hp["dense_units"]
        self.fc1 = nn.Linear(n_filters, dense_units)
        self.act = nn.ReLU()
        self.dropout = nn.Dropout(hp["dropout"])
        self.fc_out = nn.Linear(dense_units, 1)

    def forward(self, x):
        """
        x: (batch, seq_len, n_features)
        """
        # zamiana na (batch, channels=n_features, seq_len)
        x = x.transpose(1, 2)
        x = self.conv(x)
        x = self.global_pool(x)   # (batch, n_filters, 1)
        x = x.squeeze(-1)         # (batch, n_filters)
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        out = self.fc_out(x)      # (batch, 1)
        return out



CNN_BASELINE_HP = {
    "n_filters": 32,
    "kernel_size": 3,
    "n_conv_layers": 2,
    "dense_units": 64,
    "dropout": 0.1,
    "lr": 1e-3,
    "batch_size": 512,
    "epochs": 80,
}

CNN_SEARCH_SPACE = {
    "n_filters": [16, 32, 64],
    "kernel_size": [2, 3, 5],
    "n_conv_layers": [1, 2, 3],
    "dense_units": [32, 64, 128],
    "dropout": [0.0, 0.1, 0.2, 0.3],
    "lr": [1e-4, 5e-4, 1e-3],
    "batch_size": [256, 512, 1024],
    "epochs": [40, 60, 80],
}


def sample_cnn_hparams():
    hp = {}
    for k, vals in CNN_SEARCH_SPACE.items():
        hp[k] = random.choice(vals)
    return hp


def train_cnn_model(train, val, n_input, hp, device):
    train_x, train_y = to_supervised(train, n_input)
    val_x, val_y = to_supervised(val, n_input)

    n_timesteps = train_x.shape[1]
    n_features = train_x.shape[2]

    train_ds = WindowDataset(train_x, train_y)
    val_ds = WindowDataset(val_x, val_y)

    train_loader = DataLoader(train_ds, batch_size=hp["batch_size"], shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=hp["batch_size"], shuffle=False)

    model = CNNRegressor(n_features, hp).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=hp["lr"])

    best_val_loss = None
    best_state = None
    patience = 10
    no_improve = 0

    for epoch in range(hp["epochs"]):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            preds = model(xb).squeeze(-1)
            loss = criterion(preds, yb.squeeze(-1))
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                preds = model(xb).squeeze(-1)
                loss = criterion(preds, yb.squeeze(-1))
                val_losses.append(loss.item())

        mean_train = float(np.mean(train_losses))
        mean_val = float(np.mean(val_losses))
        print(f"Epoch {epoch+1}/{hp['epochs']} - "
              f"train_loss={mean_train:.4f}, val_loss={mean_val:.4f}")

        if best_val_loss is None or mean_val < best_val_loss - 1e-4:
            best_val_loss = mean_val
            best_state = model.state_dict()
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, n_features



def forecast_cnn(model, history, n_input, n_features, device):
    data = np.array(history)
    input_x = data[-n_input:, :]
    input_x = input_x.reshape((1, n_input, n_features)).astype(np.float32)
    x_tensor = torch.from_numpy(input_x).to(device)
    model.eval()
    with torch.no_grad():
        yhat = model(x_tensor).cpu().numpy()
    return yhat[0]  # shape (1,)


def evaluate_cnn_config(train, val, n_input, hp, device):
    print(f"\n[CNN] Config hp={hp}")
    model, n_features = train_cnn_model(train, val, n_input, hp, device)

    history = [x for x in train]
    predictions = []
    for i in range(len(val)):
        yhat = forecast_cnn(model, history, n_input, n_features, device)
        predictions.append(yhat)
        history.append(val[i])

    predictions = np.array(predictions)
    metrics = evaluate_forecasts_dict(val[:], predictions)
    print("[CNN] Validation metrics:", metrics)
    return model, metrics, n_features


def monte_carlo_cnn(train, val, n_input, device, n_random=3):
    configs = [("baseline", CNN_BASELINE_HP)]
    for i in range(n_random):
        hp = sample_cnn_hparams()
        configs.append((f"random_{i+1}", hp))

    results = []
    best_model = None
    best_hp = None
    best_name = None
    best_rmse = None
    best_n_features = None

    for name, hp in configs:
        print(f"\n=== [CNN] Config: {name} ===")
        model, metrics, n_features = evaluate_cnn_config(train, val, n_input, hp, device)

        entry = {"config_name": name}
        entry.update(hp)
        entry.update(metrics)
        results.append(entry)

        if best_rmse is None or metrics["RMSE"] < best_rmse:
            best_rmse = metrics["RMSE"]
            best_model = model
            best_hp = hp
            best_name = name
            best_n_features = n_features

    df = pd.DataFrame(results)
    df.to_csv("cnn_monte_carlo_results.csv", index=False)
    print("\nCNN Monte Carlo results:")
    print(df)
    print(f"\nBest CNN config: {best_name}, RMSE_val={best_rmse}")
    return best_model, best_hp, best_n_features, df


def evaluate_on_test(model, train, val, test, n_input, n_features, device):
    history = [x for x in list(train) + list(val)]
    predictions = []
    for i in range(len(test)):
        yhat = forecast_cnn(model, history, n_input, n_features, device)
        predictions.append(yhat)
        history.append(test[i])

    predictions = np.array(predictions)
    metrics = evaluate_forecasts_dict(test[:], predictions)
    print("\nFinal CNN test metrics:", metrics)
    return metrics



def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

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

    data_values = dataset.values.astype(np.float32)
    train, test, val = split_dataset(data_values)

    n_input = 1   

    best_model, best_hp, n_features, df_results = monte_carlo_cnn(
        train, val, n_input, device, n_random=6
    )

    test_metrics = evaluate_on_test(best_model, train, val, test,
                                    n_input, n_features, device)

    df_test = pd.DataFrame([test_metrics])
    df_test.to_csv("cnn_best_config_test_metrics.csv", index=False)
    print("\nSaved:")
    print(" - cnn_monte_carlo_results.csv")
    print(" - cnn_best_config_test_metrics.csv")


if __name__ == "__main__":
    main()

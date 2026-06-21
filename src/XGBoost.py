
import numpy as np
import pandas as pd
import random
from xgboost import XGBRegressor

from Common import split_dataset, evaluate_forecasts_dict




XGB_BASELINE_HP = {
    "max_depth": 6,
    "learning_rate": 0.05,
    "n_estimators": 500,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "gamma": 0.0,
    "min_child_weight": 1,
}

XGB_SEARCH_SPACE = {
    "max_depth": [3, 4, 6, 8, 10],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "n_estimators": [300, 500, 800, 1200],
    "subsample": [0.6, 0.7, 0.8, 1.0],
    "colsample_bytree": [0.5, 0.7, 0.8, 1.0],
    "gamma": [0.0, 0.1, 0.5, 1.0, 5.0],
    "min_child_weight": [1, 3, 5, 7],
}


def sample_xgb_hparams():
    hp = {}
    for k, vals in XGB_SEARCH_SPACE.items():
        hp[k] = random.choice(vals)
    return hp



def split_X_y_from_matrix(mat: np.ndarray):
    """
    mat: 2D ndarray, kolumna 0 = target, reszta = cechy
    """
    y = mat[:, 0]
    X = mat[:, 1:]
    return X, y



def build_xgb_model(hp: dict) -> XGBRegressor:
    model = XGBRegressor(
        objective="reg:squarederror",
        max_depth=hp["max_depth"],
        learning_rate=hp["learning_rate"],
        n_estimators=hp["n_estimators"],
        subsample=hp["subsample"],
        colsample_bytree=hp["colsample_bytree"],
        gamma=hp["gamma"],
        min_child_weight=hp["min_child_weight"],
        tree_method="hist",   
        n_jobs=-1,
        random_state=42,

        
        eval_metric="rmse",
        early_stopping_rounds=50,
    )
    return model



def train_xgb_model(train: np.ndarray, val: np.ndarray, hp: dict) -> XGBRegressor:
    X_train, y_train = split_X_y_from_matrix(train)
    X_val,   y_val   = split_X_y_from_matrix(val)

    model = build_xgb_model(hp)

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )


    return model


def evaluate_xgb_config(train: np.ndarray, val: np.ndarray, hp: dict):
    print(f"\n[XGBoost] Training config: {hp}")
    model = train_xgb_model(train, val, hp)


    X_val, y_val = split_X_y_from_matrix(val)
    y_val_pred = model.predict(X_val)

    y_val_true_arr = y_val.reshape(-1, 1)
    y_val_pred_arr = y_val_pred.reshape(-1, 1)

    metrics_val = evaluate_forecasts_dict(y_val_true_arr, y_val_pred_arr)

    print("[XGBoost] Validation metrics:", metrics_val)

    return model, metrics_val


def monte_carlo_xgb(train: np.ndarray, val: np.ndarray, n_random: int = 3):
    configs = [("baseline", XGB_BASELINE_HP)]
    for i in range(n_random):
        hp = sample_xgb_hparams()
        configs.append((f"random_{i+1}", hp))

    results = []
    best_model = None
    best_name = None
    best_hp = None
    best_rmse = None

    for name, hp in configs:
        print(f"\n=== [XGBoost] Config: {name} ===")
        model, metrics_val = evaluate_xgb_config(train, val, hp)

        entry = {"config_name": name}
        entry.update(hp)
        entry.update(metrics_val)
        results.append(entry)

        if best_rmse is None or metrics_val["RMSE"] < best_rmse:
            best_rmse = metrics_val["RMSE"]
            best_model = model
            best_name = name
            best_hp = hp

    df = pd.DataFrame(results)
    df.to_csv("xgboost_monte_carlo_results.csv", index=False)

    print("\nXGBoost Monte Carlo results:")
    print(df)
    print(f"\nBest XGBoost config: {best_name}, RMSE_val={best_rmse}")
    print("Best hyperparameters:", best_hp)

    return best_model, best_hp, df


def evaluate_on_test(model: XGBRegressor, train: np.ndarray, val: np.ndarray, test: np.ndarray):
    """
    Bez retrain na train+val – analogicznie jak w LSTM.
    """
    X_test, y_test = split_X_y_from_matrix(test)
    y_pred = model.predict(X_test)

    y_true_arr = y_test.reshape(-1, 1)
    y_pred_arr = y_pred.reshape(-1, 1)

    metrics_test = evaluate_forecasts_dict(y_true_arr, y_pred_arr)
    print("\nFinal XGBoost test metrics:")
    print(metrics_test)

    return metrics_test




def main():
    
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

    print("Dataset shape after preprocessing:", dataset.shape)

    data_values = dataset.values.astype(np.float32)

    train, test, val = split_dataset(data_values)

    print("Train shape:", train.shape)
    print("Val shape:  ", val.shape)
    print("Test shape: ", test.shape)


    best_model, best_hp, df_results = monte_carlo_xgb(train, val, n_random=6)

  
    test_metrics = evaluate_on_test(best_model, train, val, test)

    df_test = pd.DataFrame([test_metrics])
    df_test.to_csv("xgboost_best_config_test_metrics.csv", index=False)

    print("\nSaved:")
    print(" - xgboost_monte_carlo_results.csv")
    print(" - xgboost_best_config_test_metrics.csv")


if __name__ == "__main__":
    main()

import numpy as np
import pandas as pd
import statsmodels.api as sm

from statsmodels.stats.stattools import durbin_watson, jarque_bera
from statsmodels.stats.diagnostic import het_breuschpagan

from Common import split_dataset, evaluate_forecasts_dict




TARGET_COL = "Daily Energy (kWh)"
LAG_COL = "Daily Energy (kWh)_lag1"

COMBOS = [
    {
        "name": "C1_Lifetime_Power",
        "features": [
            "Lifetime Energy (kWh)",
            " Power_",
        ],
    },
    {
        "name": "C2_Current_Lifetime",
        "features": [
            " Current (A)",
            "Lifetime Energy (kWh)",
        ],
    },
    {
        "name": "C3_Active_Lifetime",
        "features": [
            "Active Power (kW)",
            "Lifetime Energy (kWh)",
        ],
    },
]


def build_matrix_for_combo(dataset: pd.DataFrame, features, use_lag: bool):
    df = dataset.copy()

    cols = [TARGET_COL]

    if use_lag:
        df[LAG_COL] = df[TARGET_COL].shift(1)
        cols.append(LAG_COL)

    cols.extend(features)

    df_sub = df[cols].dropna().copy()
    values = df_sub.values.astype(np.float32)
    return values, df_sub


def split_X_y(block: np.ndarray):
    y = block[:, 0]
    X = block[:, 1:]
    return X, y


def run_ols_for_combo(dataset: pd.DataFrame, combo_name: str, features, use_lag: bool):
    """
    Trenuje OLS na train, liczy metryki na val i test.
    Zwraca:
      - val_metrics, test_metrics, n_obs
      - a także (data_values, train, val, test) gdybyśmy chcieli później odtworzyć model.
    """
    print(f"\n=== Kombinacja: {combo_name}, lag_Y={use_lag} ===")

    data_values, df_used = build_matrix_for_combo(dataset, features, use_lag)
    print("Użyte kolumny:", df_used.columns.tolist())
    print("Rozmiar po dropna:", df_used.shape)

    train, test, val = split_dataset(data_values)

    X_train, y_train = split_X_y(train)
    X_val,   y_val   = split_X_y(val)
    X_test,  y_test  = split_X_y(test)

    X_train_sm = sm.add_constant(X_train, has_constant="add")
    X_val_sm   = sm.add_constant(X_val,   has_constant="add")
    X_test_sm  = sm.add_constant(X_test,  has_constant="add")

    model = sm.OLS(y_train, X_train_sm)
    results = model.fit()

    y_val_pred  = results.predict(X_val_sm)
    y_test_pred = results.predict(X_test_sm)

    y_val_true_arr  = y_val.reshape(-1, 1)
    y_val_pred_arr  = y_val_pred.reshape(-1, 1)
    y_test_true_arr = y_test.reshape(-1, 1)
    y_test_pred_arr = y_test_pred.reshape(-1, 1)

    val_metrics  = evaluate_forecasts_dict(y_val_true_arr,  y_val_pred_arr)
    test_metrics = evaluate_forecasts_dict(y_test_true_arr, y_test_pred_arr)

    print("VAL metrics:", val_metrics)
    print("TEST metrics:", test_metrics)

    return (
        val_metrics,
        test_metrics,
        df_used.shape[0],
        data_values,  
    )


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

    print("Rozmiar datasetu po preprocessing'u:", dataset.shape)

    rows = []
    
    ar1_runs = []

    for combo in COMBOS:
        combo_name = combo["name"]
        features   = combo["features"]

        val_metrics_plain, test_metrics_plain, n_obs_plain, _ = run_ols_for_combo(
            dataset, combo_name, features, use_lag=False
        )

        for set_name, metrics in [("val", val_metrics_plain), ("test", test_metrics_plain)]:
            row = {
                "combo_name": combo_name,
                "variant": "plain",
                "set": set_name,
                "n_obs": n_obs_plain,
            }
            row.update(metrics)
            rows.append(row)

        # Wariant AR1
        val_metrics_ar, test_metrics_ar, n_obs_ar, data_values_ar = run_ols_for_combo(
            dataset, combo_name, features, use_lag=True
        )

        for set_name, metrics in [("val", val_metrics_ar), ("test", test_metrics_ar)]:
            row = {
                "combo_name": combo_name,
                "variant": "AR1",
                "set": set_name,
                "n_obs": n_obs_ar,
            }
            row.update(metrics)
            rows.append(row)


        ar1_runs.append({
            "combo_name": combo_name,
            "features": features,
            "data_values": data_values_ar,
            "val_metrics": val_metrics_ar,
            "test_metrics": test_metrics_ar,
            "n_obs": n_obs_ar,
        })

    df_results = pd.DataFrame(rows)
    df_results.to_csv("linear_regression_hellwig_top3_results.csv", index=False)
    print("\nZapisano wyniki do linear_regression_hellwig_top3_results.csv")
    print(df_results)

    

    best_entry = None
    best_rmse = None
    for entry in ar1_runs:
        rmse_test = entry["test_metrics"]["RMSE"]
        if best_rmse is None or rmse_test < best_rmse:
            best_rmse = rmse_test
            best_entry = entry

    print("\n===== Najlepszy model AR1 (wg RMSE na teście) =====")
    print("combo_name:", best_entry["combo_name"])
    print("features:", best_entry["features"])
    print("test RMSE:", best_entry["test_metrics"]["RMSE"])

    

    
    data_values = best_entry["data_values"]
    train, test, val = split_dataset(data_values)

    
    X_train, y_train = split_X_y(train)
    X_train_sm = sm.add_constant(X_train, has_constant="add")

    model_best = sm.OLS(y_train, X_train_sm)
    res_best = model_best.fit()

    
    resid = res_best.resid
    fitted = res_best.fittedvalues

    
    dw = durbin_watson(resid)

    
    jb_stat, jb_pvalue, skew, kurtosis = jarque_bera(resid)

    
    bp_test = het_breuschpagan(resid, X_train_sm)
    bp_stat, bp_pvalue, bp_fvalue, bp_f_pvalue = bp_test

    diag = {
        "combo_name": best_entry["combo_name"],
        "features": str(best_entry["features"]),
        "n_obs_train": train.shape[0],
        "R2": res_best.rsquared,
        "Adj_R2": res_best.rsquared_adj,
        "Durbin_Watson": dw,
        "JB_stat": jb_stat,
        "JB_pvalue": jb_pvalue,
        "Skew_resid": skew,
        "Kurtosis_resid": kurtosis,
        "BP_stat": bp_stat,
        "BP_pvalue": bp_pvalue,
        "BP_F_stat": bp_fvalue,
        "BP_F_pvalue": bp_f_pvalue,
    }

    df_diag = pd.DataFrame([diag])
    df_diag.to_csv("linear_regression_hellwig_best_AR1_diagnostics.csv", index=False)
    print("\nZapisano diagnostykę najlepszego AR1 do linear_regression_hellwig_best_AR1_diagnostics.csv")
    print(df_diag)


if __name__ == "__main__":
    main()

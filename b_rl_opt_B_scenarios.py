import os
import optuna
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor
from stable_baselines3 import PPO, DQN
import warnings

warnings.filterwarnings("ignore")

# -----------------------
# Config
# -----------------------
OUTPUT_DIR = "b_rl_opt_out"
os.makedirs(OUTPUT_DIR, exist_ok=True)
USE_LOGY = True
TOP_N = 20

# -----------------------
# Load B dataset (Appliances Energy Prediction)
# -----------------------
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00374/energydata_complete.csv"
df = pd.read_csv(url)

# Target: Appliances
y = df["Appliances"].values
if USE_LOGY:
    y = np.log1p(y)
X = df.drop(columns=["date", "Appliances"]).copy()

# Add time features
df["date"] = pd.to_datetime(df["date"])
X["hour"] = df["date"].dt.hour
X["dayofweek"] = df["date"].dt.dayofweek
X["month"] = df["date"].dt.month
X["is_weekend"] = (df["date"].dt.dayofweek >= 5).astype(int)

# -----------------------
# Utility
# -----------------------
def evaluate_model(model, X, y):
    tscv = TimeSeriesSplit(n_splits=5)
    r2_scores, rmses = [], []
    for train_idx, test_idx in tscv.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        r2_scores.append(r2_score(y_test, y_pred))
        rmses.append(mean_squared_error(y_test, y_pred, squared=False))
    return np.mean(r2_scores), np.mean(rmses)

# -----------------------
# Scenario Builder
# -----------------------
def get_scenario_data(scenario):
    X_mod = X.copy()
    y_mod = y.copy()
    if scenario in [2,4]:
        noise = np.random.normal(0, 0.01, size=X_mod.shape)
        X_mod = X_mod + noise
    if scenario in [3,4]:
        lr = LinearRegression()
        lr.fit(X, y)
        coef_imp = np.abs(lr.coef_)
        top_idx = np.argsort(coef_imp)[-TOP_N:]
        X_mod = X.iloc[:, top_idx]
    return X_mod, y_mod

# -----------------------
# Run scenarios
# -----------------------
results = []
for scenario in [1,2,3,4]:
    Xs, ys = get_scenario_data(scenario)

    # Baseline XGBoost
    base_model = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, random_state=42)
    r2_base, rmse_base = evaluate_model(base_model, Xs, ys)

    results.append({
        "Scenario": scenario,
        "Baseline_R2": r2_base,
        "Baseline_RMSE": rmse_base
    })

# Save results
out_csv = os.path.join(OUTPUT_DIR, "RL_OPT_balanced_B.csv")
pd.DataFrame(results).to_csv(out_csv, index=False)
print(f"Saved results to {out_csv}")

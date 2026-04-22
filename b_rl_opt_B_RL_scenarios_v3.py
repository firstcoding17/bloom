
import os
import numpy as np
import optuna
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import r2_score
from sklearn.preprocessing import PowerTransformer
import pandas as pd

# =============================
# 설정
# =============================
USE_TARGET_LAGS = True
USE_LOGY = False
USE_YEOJOHNSON = True
SPEED_MODE = False

PPO_TRIALS = 12 if SPEED_MODE else 30
DQN_TRIALS = 12 if SPEED_MODE else 30

# =============================
# 데이터 로드
# =============================
df = pd.read_csv("energydata_complete.csv")
df = df.sort_values("date").reset_index(drop=True)

# Lag & rolling features
if USE_TARGET_LAGS:
    df["Appliances_lag1"] = df["Appliances"].shift(1)
    df["Appliances_lag2"] = df["Appliances"].shift(2)

for col in ["T1", "RH_1", "T_out", "RH_out", "lights"]:
    if col in df.columns:
        df[f"{col}_roll3"] = df[col].rolling(3, min_periods=1).mean()
        df[f"{col}_roll6"] = df[col].rolling(6, min_periods=1).mean()

df = df.dropna().reset_index(drop=True)

X = df.drop(columns=["Appliances", "date"])
y = df["Appliances"].values

if USE_LOGY:
    y = np.log1p(y)
elif USE_YEOJOHNSON:
    pt = PowerTransformer(method="yeo-johnson")
    y = pt.fit_transform(y.reshape(-1,1)).ravel()

# =============================
# 베이스라인 R2 계산
# =============================
tscv = TimeSeriesSplit(n_splits=5)
base_scores = []

for train_idx, test_idx in tscv.split(X):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    model = xgb.XGBRegressor(
        n_estimators=600, max_depth=7, learning_rate=0.05, n_jobs=-1
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    base_scores.append(r2_score(y_test, y_pred))

base_r2 = np.mean(base_scores)
print(f"Baseline TS-CV R²: {base_r2:.4f}")

# =============================
# Optuna 튜닝 (대신 RL을 흉내)
# =============================
def objective(trial):
    params = {
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3),
        "n_estimators": trial.suggest_int("n_estimators", 200, 1200),
        "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
    }

    scores = []
    for train_idx, test_idx in tscv.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        model = xgb.XGBRegressor(**params, n_jobs=-1)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        scores.append(r2_score(y_test, y_pred))

    mean_r2 = np.mean(scores)
    improve = mean_r2 - base_r2
    return improve

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=20)

print("Best params:", study.best_params)
print("Best improvement over baseline:", study.best_value)

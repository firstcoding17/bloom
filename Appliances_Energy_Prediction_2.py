"""
Appliances Energy Prediction (UCI) — 4 Scenarios for ALL models
S1: No-Leak Baseline (모든 모델)
S2: S1의 각 모델별 노이즈 커브
S3: RF 중요도 기반 Top-N(공통 순위)로 모든 모델 평가
S4: 각 모델에서 S3 성능 최고인 Top-N으로 노이즈 커브

Outputs -> ./appl_exp4_out/
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import re

from sklearn.model_selection import KFold, train_test_split, cross_validate, GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

# Optional models
try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except Exception:
    HAS_XGB = False
try:
    from lightgbm import LGBMRegressor
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00374/energydata_complete.csv"
RANDOM_SEED = 42
CV = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

NOISE_LEVELS = [0.00, 0.02, 0.05, 0.10]
TOPN_LIST = [3, 5, 10, 20]

OUTDIR = Path("appl_exp4_out")
OUTDIR.mkdir(exist_ok=True)

def sanitize(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]+", "", name)

# ---------- Data ----------
def load_data_from_url():
    df = pd.read_csv(URL, parse_dates=["date"])
    df["hour"] = df["date"].dt.hour
    df["dayofweek"] = df["date"].dt.dayofweek
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    y = df["Appliances"].copy()
    X = df.drop(columns=["date", "Appliances"]).copy()
    return X, y

# ---------- Models ----------
def build_models():
    models = {
        "OLS": Pipeline([("scaler", StandardScaler()), ("lr", LinearRegression())]),
        "Ridge": GridSearchCV(
            Pipeline([("scaler", StandardScaler()), ("ridge", Ridge())]),
            param_grid={"ridge__alpha":[0.1, 1.0, 3.0, 10.0]},
            cv=CV, scoring="neg_mean_squared_error", n_jobs=-1
        ),
        "Lasso": GridSearchCV(
            Pipeline([("scaler", StandardScaler()), ("lasso", Lasso(max_iter=20000))]),
            param_grid={"lasso__alpha":[0.0005, 0.001, 0.01, 0.1]},
            cv=CV, scoring="neg_mean_squared_error", n_jobs=-1
        ),
        "RandomForest": GridSearchCV(
            RandomForestRegressor(random_state=RANDOM_SEED, n_jobs=-1),
            param_grid={"n_estimators":[200,400], "max_depth":[None,10], "min_samples_leaf":[1,3]},
            cv=CV, scoring="neg_mean_squared_error", n_jobs=-1
        ),
        "GradientBoosting": GridSearchCV(
            GradientBoostingRegressor(random_state=RANDOM_SEED),
            param_grid={"n_estimators":[200,400], "learning_rate":[0.05,0.1], "max_depth":[3,5]},
            cv=CV, scoring="neg_mean_squared_error", n_jobs=-1
        ),
    }
    if HAS_XGB:
        models["XGBoost"] = GridSearchCV(
            XGBRegressor(objective="reg:squarederror", random_state=RANDOM_SEED, n_jobs=-1),
            param_grid={"n_estimators":[200,400], "learning_rate":[0.05,0.1], "max_depth":[3,5]},
            cv=CV, scoring="neg_mean_squared_error", n_jobs=-1
        )
    if HAS_LGBM:
        models["LightGBM"] = GridSearchCV(
            LGBMRegressor(random_state=RANDOM_SEED),
            param_grid={"n_estimators":[200,400], "learning_rate":[0.05,0.1], "max_depth":[-1,10]},
            cv=CV, scoring="neg_mean_squared_error", n_jobs=-1
        )
    return models

# ---------- Utils ----------
def best_estimator(estimator):
    return estimator.best_estimator_ if isinstance(estimator, GridSearchCV) else estimator

def evaluate_model(estimator, X, y, label=""):
    # 내부 CV가 있으면 먼저 튠
    estimator.fit(X, y)
    est = best_estimator(estimator)

    scores = cross_validate(est, X, y, cv=CV,
                            scoring={"mse":"neg_mean_squared_error","r2":"r2"},
                            n_jobs=-1, return_train_score=False)
    cv_mse = -scores["test_mse"].mean()
    cv_r2  = scores["test_r2"].mean()

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=RANDOM_SEED)
    est.fit(Xtr, ytr)
    pred = est.predict(Xte)
    ho_mse = mean_squared_error(yte, pred)
    ho_r2  = r2_score(yte, pred)

    params = estimator.best_params_ if isinstance(estimator, GridSearchCV) else {}
    return {"Label": label, "CV_MSE": cv_mse, "CV_R2": cv_r2,
            "Holdout_MSE": ho_mse, "Holdout_R2": ho_r2,
            "Model": label.split("_")[-1], "BestParams": params}

def get_rf_ranking(X, y):
    """공정한 Top-N 선정을 위해 RF 한 번 학습해서 전역 피처 순위 사용"""
    rf = RandomForestRegressor(n_estimators=400, random_state=RANDOM_SEED, n_jobs=-1)
    rf.fit(X, y)
    imps = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    imps.to_csv(OUTDIR / "global_feature_importance_RF.csv")
    return imps

def inject_noise(Xarr, noise_ratio, rng):
    if noise_ratio == 0.0:
        return Xarr.copy()
    eps = rng.normal(0.0, noise_ratio, size=Xarr.shape)
    return Xarr * (1.0 + eps)

# ---------- Scenarios ----------
def scenario1_all(models, X, y):
    rows = []
    fitted = {}
    for name, m in models.items():
        res = evaluate_model(m, X, y, label=f"S1_NoLeak_{name}")
        rows.append(res)
        fitted[name] = m  # grid 포함해서 저장 (추후 재사용시 best_estimator 꺼냄)
    df = pd.DataFrame(rows).sort_values("Holdout_R2", ascending=False).reset_index(drop=True)
    df.to_csv(OUTDIR / "S1_results.csv", index=False)
    return df, fitted

def scenario2_noise_all(models, X, y):
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    Xtr, Xte, ytr, yte = train_test_split(X.values, y.values, test_size=0.3, random_state=RANDOM_SEED)

    for name, m in models.items():
        est = best_estimator(m)
        # 먼저 원본으로 한 번 맞춰서 초기화
        est.fit(Xtr, ytr)
        for nz in NOISE_LEVELS:
            Xtr_n = inject_noise(Xtr, nz, rng)
            Xte_n = inject_noise(Xte, nz, rng)
            est.fit(Xtr_n, ytr)
            pred = est.predict(Xte_n)
            rows.append({
                "Model": name, "Label": f"S2_Noise_{name}", "Noise": nz,
                "Holdout_MSE": mean_squared_error(yte, pred),
                "Holdout_R2": r2_score(yte, pred)
            })

        # 그래프 저장
        dfm = pd.DataFrame([r for r in rows if r["Model"]==name]).sort_values("Noise")
        plt.figure()
        plt.plot(dfm["Noise"], dfm["Holdout_R2"], marker="o")
        plt.xlabel("Noise (std ratio)"); plt.ylabel("Holdout R²")
        plt.title(f"S2 Noise — {name}")
        plt.grid(True, axis="y")
        plt.savefig(OUTDIR / f"S2_noise_r2_{sanitize(name)}.png", bbox_inches="tight")
        plt.close()

        plt.figure()
        plt.plot(dfm["Noise"], dfm["Holdout_MSE"], marker="o")
        plt.xlabel("Noise (std ratio)"); plt.ylabel("Holdout MSE")
        plt.title(f"S2 Noise — {name}")
        plt.grid(True, axis="y")
        plt.savefig(OUTDIR / f"S2_noise_mse_{sanitize(name)}.png", bbox_inches="tight")
        plt.close()

    df = pd.DataFrame(rows).sort_values(["Model","Noise"]).reset_index(drop=True)
    df.to_csv(OUTDIR / "S2_noise_results.csv", index=False)
    return df

def scenario3_topn_all(models, X, y):
    ranking = get_rf_ranking(X, y)  # 공통 랭킹
    rows = []
    for name, m in models.items():
        for n in TOPN_LIST:
            feats = list(ranking.head(n).index)
            Xn = X[feats].copy()
            res = evaluate_model(m, Xn, y, label=f"S3_Top{n}_{name}")
            res["TopN"] = n
            res["SelectedFeatures"] = "|".join(feats)
            rows.append(res)

    df = pd.DataFrame(rows).sort_values(["TopN","Holdout_R2"], ascending=[True, False]).reset_index(drop=True)
    df.to_csv(OUTDIR / "S3_topn_results.csv", index=False)

    # 모델별 R² vs TopN 그래프
    for name in models.keys():
        d = df[df["Model"]==name].sort_values("TopN")
        plt.figure()
        plt.plot(d["TopN"], d["Holdout_R2"], marker="o")
        plt.xlabel("Top-N features"); plt.ylabel("Holdout R²")
        plt.title(f"S3 Top-N — {name}")
        plt.grid(True, axis="y")
        plt.savefig(OUTDIR / f"S3_topn_r2_{sanitize(name)}.png", bbox_inches="tight")
        plt.close()
    return df

def scenario4_topn_noise_all(models, X, y, s3_df):
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []

    for name in models.keys():
        # 각 모델에서 S3 성능이 최대인 TopN 선택 (동률이면 작은 N)
        s3_m = s3_df[s3_df["Model"]==name]
        best = s3_m.sort_values(["Holdout_R2","TopN"], ascending=[False, True]).iloc[0]
        bestN = int(best["TopN"])
        feats = best["SelectedFeatures"].split("|")

        Xarr = X[feats].values; yarr = y.values
        Xtr, Xte, ytr, yte = train_test_split(Xarr, yarr, test_size=0.3, random_state=RANDOM_SEED)

        est = best_estimator(models[name])
        est.fit(Xtr, ytr)

        model_rows = []
        for nz in NOISE_LEVELS:
            Xtr_n = inject_noise(Xtr, nz, rng)
            Xte_n = inject_noise(Xte, nz, rng)
            est.fit(Xtr_n, ytr)
            pred = est.predict(Xte_n)
            r = {
                "Model": name, "Label": f"S4_Top{bestN}_Noise_{name}",
                "TopN": bestN, "Noise": nz,
                "Holdout_MSE": mean_squared_error(yte, pred),
                "Holdout_R2": r2_score(yte, pred)
            }
            rows.append(r); model_rows.append(r)

        # 그래프 저장
        dfm = pd.DataFrame(model_rows).sort_values("Noise")
        plt.figure()
        plt.plot(dfm["Noise"], dfm["Holdout_R2"], marker="o")
        plt.xlabel("Noise (std ratio)"); plt.ylabel("Holdout R²")
        plt.title(f"S4 Top{bestN} + Noise — {name}")
        plt.grid(True, axis="y")
        plt.savefig(OUTDIR / f"S4_top{bestN}_noise_r2_{sanitize(name)}.png", bbox_inches="tight")
        plt.close()

        plt.figure()
        plt.plot(dfm["Noise"], dfm["Holdout_MSE"], marker="o")
        plt.xlabel("Noise (std ratio)"); plt.ylabel("Holdout MSE")
        plt.title(f"S4 Top{bestN} + Noise — {name}")
        plt.grid(True, axis="y")
        plt.savefig(OUTDIR / f"S4_top{bestN}_noise_mse_{sanitize(name)}.png", bbox_inches="tight")
        plt.close()

    df = pd.DataFrame(rows).sort_values(["Model","Noise"]).reset_index(drop=True)
    df.to_csv(OUTDIR / "S4_topn_noise_results.csv", index=False)
    return df

# ---------- Main ----------
def main():
    print("Loading data ...")
    X, y = load_data_from_url()
    models = build_models()

    print("▶ S1: Baseline (all models)")
    s1_df, fitted = scenario1_all(models, X, y); print(s1_df)

    print("▶ S2: Noise curves (all models)")
    s2_df = scenario2_noise_all(models, X, y); print(s2_df.head())

    print("▶ S3: Top-N (global RF ranking, all models)")
    s3_df = scenario3_topn_all(models, X, y); print(s3_df.head())

    print("▶ S4: Top-N(best per model) + Noise (all models)")
    s4_df = scenario4_topn_noise_all(models, X, y, s3_df); print(s4_df.head())

    print("\nOutputs ->", OUTDIR.resolve())

if __name__ == "__main__":
    main()

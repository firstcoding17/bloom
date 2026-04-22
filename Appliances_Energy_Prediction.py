import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, KFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

RANDOM_SEED = 42
CV = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

# 1) URL에서 데이터 로드
URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00374/energydata_complete.csv"
df = pd.read_csv(URL, parse_dates=["date"])

# 2) 타깃/피처 분리 + 간단 시간 파생 (누수 금지)
df["hour"] = df["date"].dt.hour
df["dayofweek"] = df["date"].dt.dayofweek
df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)

y = df["Appliances"]
X = df.drop(columns=["date", "Appliances"])  # 타깃과 원본 시간열 제외

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=RANDOM_SEED
)

# 3) 모델 & 탐색 공간
models = {
    "GradientBoosting": (
        GradientBoostingRegressor(random_state=RANDOM_SEED),
        {"learning_rate": [0.05, 0.1], "n_estimators": [200, 400], "max_depth": [3, 5]}
    ),
    "RandomForest": (
        RandomForestRegressor(random_state=RANDOM_SEED, n_jobs=-1),
        {"n_estimators": [200, 400], "max_depth": [None, 10], "min_samples_leaf": [1, 3]}
    ),
    "XGBoost": (
        XGBRegressor(objective="reg:squarederror", random_state=RANDOM_SEED, n_jobs=-1),
        {"learning_rate": [0.05, 0.1], "n_estimators": [200, 400], "max_depth": [3, 5]}
    ),
    "LightGBM": (
        LGBMRegressor(random_state=RANDOM_SEED),
        {"learning_rate": [0.05, 0.1], "n_estimators": [200, 400], "max_depth": [-1, 10]}
    ),
    "KNN": (
        Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsRegressor())]),
        {"knn__n_neighbors": [3, 5, 7]}
    ),
    "SVR": (
        Pipeline([("scaler", StandardScaler()), ("svr", SVR())]),
        {"svr__kernel": ["rbf"], "svr__C": [3, 10], "svr__epsilon": [0.1, 0.2]}
    ),
}

def cv_mse(model, X, y):
    scores = cross_validate(model, X, y, cv=CV, scoring="neg_mean_squared_error", n_jobs=-1)
    return -scores["test_score"].mean()

def evaluate(name, base_est, param_grid):
    grid = GridSearchCV(base_est, param_grid, cv=CV, scoring="r2", n_jobs=-1)
    grid.fit(X_train, y_train)
    best = grid.best_estimator_

    # CV 점수(최적 모델로 재평가)
    cv_r2 = grid.best_score_
    cv_mse_val = cv_mse(best, X_train, y_train)

    # Holdout
    y_pred = best.predict(X_test)
    hold_mse = mean_squared_error(y_test, y_pred)
    hold_r2 = r2_score(y_test, y_pred)

    return {
        "Model": name,
        "CV_MSE": cv_mse_val,
        "CV_R2": cv_r2,
        "Holdout_MSE": hold_mse,
        "Holdout_R2": hold_r2,
        "BestParams": grid.best_params_
    }, best

rows = []
bests = {}
for name, (est, grid) in models.items():
    res, best_est = evaluate(name, est, grid)
    rows.append(res)
    bests[name] = best_est

res_df = pd.DataFrame(rows).sort_values("Holdout_R2", ascending=False).reset_index(drop=True)
print("\n=== Appliances 비선형 모델 성능 비교 (URL 로드) ===")
print(res_df.to_string(index=False))

# 중요도 저장 (트리/부스팅류만)
for key in ["GradientBoosting", "RandomForest", "XGBoost", "LightGBM"]:
    if key in bests and hasattr(bests[key], "feature_importances_"):
        imps = pd.Series(bests[key].feature_importances_, index=X.columns).sort_values(ascending=False)
        imps.to_csv(f"appliances_importance_{key}.csv", index=True)

res_df.to_csv("appliances_nonlinear_results.csv", index=False)

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_squared_error, r2_score

# 1. 데이터 불러오기
df = pd.read_csv("energydata_complete.csv")
X = df.drop(columns=["date", "Appliances"])
y = df["Appliances"]

# 2. 데이터 분할
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# 3. 모델 & 파라미터 설정
models = {
    "GradientBoosting": (
        GradientBoostingRegressor(),
        {"learning_rate": [0.05, 0.1], "n_estimators": [200, 400], "max_depth": [3, 5]}
    ),
    "RandomForest": (
        RandomForestRegressor(random_state=42),
        {"n_estimators": [200, 400], "max_depth": [None, 10], "min_samples_leaf": [1, 3]}
    ),
    "XGBoost": (
        XGBRegressor(objective='reg:squarederror', random_state=42),
        {"learning_rate": [0.05, 0.1], "n_estimators": [200, 400], "max_depth": [3, 5]}
    ),
    "LightGBM": (
        LGBMRegressor(random_state=42),
        {"learning_rate": [0.05, 0.1], "n_estimators": [200, 400], "max_depth": [-1, 10]}
    ),
    "KNN": (
        Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsRegressor())]),
        {"knn__n_neighbors": [3, 5, 7]}
    ),
    "SVR": (
        Pipeline([("scaler", StandardScaler()), ("svr", SVR())]),
        {"svr__kernel": ["rbf"], "svr__C": [1, 10], "svr__epsilon": [0.1, 0.2]}
    )
}

# 4. 교차검증 + 홀드아웃 평가
results = []
kf = KFold(n_splits=5, shuffle=True, random_state=42)

for name, (model, params) in models.items():
    grid = GridSearchCV(model, params, cv=kf, scoring="r2", n_jobs=-1)
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_

    # CV 점수
    cv_r2 = grid.best_score_
    cv_mse = -GridSearchCV(model, params, cv=kf, scoring="neg_mean_squared_error", n_jobs=-1) \
        .fit(X_train, y_train).best_score_

    # Holdout 점수
    y_pred = best_model.predict(X_test)
    holdout_r2 = r2_score(y_test, y_pred)
    holdout_mse = mean_squared_error(y_test, y_pred)

    results.append({
        "Model": name,
        "CV_MSE": cv_mse,
        "CV_R2": cv_r2,
        "Holdout_MSE": holdout_mse,
        "Holdout_R2": holdout_r2,
        "BestParams": grid.best_params_
    })

# 5. 결과 출력
results_df = pd.DataFrame(results)
print("=== Appliances 비선형 모델 성능 비교 ===")
print(results_df.sort_values("Holdout_R2", ascending=False))

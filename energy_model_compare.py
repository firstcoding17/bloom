import pandas as pd
import numpy as np

from sklearn.model_selection import KFold, GridSearchCV, cross_validate
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

RANDOM_SEED = 42
CV = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

def load_data():
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00242/ENB2012_data.xlsx"
    df = pd.read_excel(url)
    df.columns = ["Relative_Compactness", "Surface_Area", "Wall_Area", "Roof_Area",
                  "Overall_Height", "Orientation", "Glazing_Area", "Glazing_Area_Distribution",
                  "Heating_Load", "Cooling_Load"]
    X = df.iloc[:, 0:8].copy()
    y1 = df["Heating_Load"].copy()
    y2 = df["Cooling_Load"].copy()
    return X, {"Heating_Load": y1, "Cooling_Load": y2}

def build_models():
    models = {}

    # --- 선형 계열
    models["OLS"] = Pipeline([
        ("lr", LinearRegression())
    ])

    models["Ridge"] = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(random_state=RANDOM_SEED))]),
        param_grid={"ridge__alpha": [0.1, 1.0, 3.0, 10.0]},
        cv=CV, scoring="neg_mean_squared_error", n_jobs=-1
    )

    models["Lasso"] = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("lasso", Lasso(max_iter=20000, random_state=RANDOM_SEED))]),
        param_grid={"lasso__alpha": [0.0005, 0.001, 0.01, 0.1]},
        cv=CV, scoring="neg_mean_squared_error", n_jobs=-1
    )

    # --- 비선형(다항 특징 + Ridge)
    models["Poly2+Ridge"] = GridSearchCV(
        Pipeline([
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("scaler", StandardScaler(with_mean=False)),  # 희소/큰 특성 수 고려
            ("ridge", Ridge(random_state=RANDOM_SEED))
        ]),
        param_grid={"ridge__alpha": [0.3, 1.0, 3.0]},
        cv=CV, scoring="neg_mean_squared_error", n_jobs=-1
    )

    # --- 트리/부스팅
    models["RandomForest"] = GridSearchCV(
        RandomForestRegressor(random_state=RANDOM_SEED, n_jobs=-1),
        param_grid={
            "n_estimators": [200, 400],
            "max_depth": [None, 8, 12],
            "min_samples_leaf": [1, 2, 4]
        },
        cv=CV, scoring="neg_mean_squared_error", n_jobs=-1
    )

    models["GradientBoosting"] = GridSearchCV(
        GradientBoostingRegressor(random_state=RANDOM_SEED),
        param_grid={
            "n_estimators": [200, 400],
            "learning_rate": [0.03, 0.06, 0.1],
            "max_depth": [2, 3]
        },
        cv=CV, scoring="neg_mean_squared_error", n_jobs=-1
    )

    # --- 거리 기반
    models["KNN"] = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsRegressor())]),
        param_grid={"knn__n_neighbors": [3, 5, 7, 9]},
        cv=CV, scoring="neg_mean_squared_error", n_jobs=-1
    )

    # --- 커널 기반
    models["SVR"] = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("svr", SVR())]),
        param_grid={
            "svr__C": [1.0, 3.0, 10.0],
            "svr__epsilon": [0.05, 0.1, 0.2],
            "svr__kernel": ["rbf"]
        },
        cv=CV, scoring="neg_mean_squared_error", n_jobs=-1
    )

    return models

def evaluate_model(model, X, y):
    """
    GridSearchCV가 들어오면 내부 best_estimator_를 써서
    MSE, R2를 cross_validate로 재평가한다.
    """
    # 적합(그리드 탐색이면 여기서 튠)
    model.fit(X, y)

    # 최종 평가용 추정기 선택
    if isinstance(model, GridSearchCV):
        est = model.best_estimator_
        best_params = model.best_params_
    else:
        est = model
        best_params = {}

    scores = cross_validate(
        est, X, y,
        cv=CV,
        scoring={"mse": "neg_mean_squared_error", "r2": "r2"},
        n_jobs=-1,
        return_train_score=False
    )
    mse_mean = -scores["test_mse"].mean()
    mse_std = scores["test_mse"].std()
    r2_mean = scores["test_r2"].mean()
    r2_std = scores["test_r2"].std()
    return mse_mean, mse_std, r2_mean, r2_std, best_params

def main():
    X, targets = load_data()
    models = build_models()

    rows = []
    for target_name, y in targets.items():
        for mname, m in models.items():
            mse_mean, mse_std, r2_mean, r2_std, best_params = evaluate_model(m, X, y)
            rows.append({
                "Target": target_name,
                "Model": mname,
                "MSE_mean": mse_mean,
                "MSE_std": mse_std,
                "R2_mean": r2_mean,
                "R2_std": r2_std,
                "BestParams": best_params
            })
            print(f"[{target_name}] {mname}  MSE={mse_mean:.4f} (±{mse_std:.4f})  "
                  f"R2={r2_mean:.4f} (±{r2_std:.4f})  params={best_params}")

    df = pd.DataFrame(rows)
    # 보기 좋게 정렬: Target별 R2 내림차순
    out = (df.sort_values(["Target", "R2_mean"], ascending=[True, False])
             .reset_index(drop=True))
    print("\n=== Model Comparison (5-Fold CV) ===")
    print(out.to_string(index=False))

    # CSV 저장(강화학습 보상 기준/베이스라인 아카이브용)
    out.to_csv("energy_model_comparison.csv", index=False)

    # 트리계열 중요도(참고): Heating 기준만 예시 출력
    rf_row = out[(out["Target"]=="Heating_Load") & (out["Model"]=="RandomForest")]
    if not rf_row.empty:
        # 재학습해서 feature_importances_ 추출
        rf = models["RandomForest"]
        rf.fit(X, targets["Heating_Load"])
        best_rf = rf.best_estimator_ if isinstance(rf, GridSearchCV) else rf
        if hasattr(best_rf, "feature_importances_"):
            imps = best_rf.feature_importances_
            feat = pd.Series(imps, index=X.columns).sort_values(ascending=False)
            print("\n[Heating_Load] RandomForest Feature Importances:")
            print(feat.round(4))

if __name__ == "__main__":
    main()

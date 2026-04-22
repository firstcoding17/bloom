import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import KFold, train_test_split, cross_validate, GridSearchCV
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

RANDOM_SEED = 42
CV = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

def load_data():
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00242/ENB2012_data.xlsx"
    df = pd.read_excel(url)
    df.columns = ["Relative_Compactness","Surface_Area","Wall_Area","Roof_Area",
                  "Overall_Height","Orientation","Glazing_Area","Glazing_Area_Distribution",
                  "Heating_Load","Cooling_Load"]
    return df

def evaluate_model(model, X, y):
    # 튜닝 객체면 내부에서 fit시 그리드 탐색 먼저 수행
    model.fit(X, y)
    est = model.best_estimator_ if isinstance(model, GridSearchCV) else model

    scores = cross_validate(
        est, X, y, cv=CV,
        scoring={"mse":"neg_mean_squared_error","r2":"r2"},
        n_jobs=-1, return_train_score=False
    )
    cv_mse = -scores["test_mse"].mean()
    cv_r2  = scores["test_r2"].mean()

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=RANDOM_SEED)
    est.fit(Xtr, ytr)
    pred = est.predict(Xte)
    ho_mse = mean_squared_error(yte, pred)
    ho_r2  = r2_score(yte, pred)

    return cv_mse, cv_r2, ho_mse, ho_r2, est

def build_models():
    models = {
        # 선형 계열
        "OLS": LinearRegression(),
        "Ridge": Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=0.1, random_state=RANDOM_SEED))]),
        "Lasso": Pipeline([("scaler", StandardScaler()), ("lasso", Lasso(alpha=0.001, max_iter=20000, random_state=RANDOM_SEED))]),

        # 다항 특징 + Ridge (가벼운 비선형)
        "Poly2+Ridge": GridSearchCV(
            Pipeline([("poly", PolynomialFeatures(degree=2, include_bias=False)),
                      ("scaler", StandardScaler(with_mean=False)),
                      ("ridge", Ridge(random_state=RANDOM_SEED))]),
            param_grid={"ridge__alpha":[0.3,1.0,3.0]},
            cv=CV, scoring="neg_mean_squared_error", n_jobs=-1
        ),

        # 트리/부스팅
        "RandomForest": GridSearchCV(
            RandomForestRegressor(random_state=RANDOM_SEED, n_jobs=-1),
            param_grid={"n_estimators":[200,400], "max_depth":[None,10], "min_samples_leaf":[1,2]},
            cv=CV, scoring="neg_mean_squared_error", n_jobs=-1
        ),
        "GradientBoosting": GridSearchCV(
            GradientBoostingRegressor(random_state=RANDOM_SEED),
            param_grid={"n_estimators":[200,400], "learning_rate":[0.06,0.1], "max_depth":[2,3]},
            cv=CV, scoring="neg_mean_squared_error", n_jobs=-1
        ),

        # 거리/커널
        "KNN": GridSearchCV(
            Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsRegressor())]),
            param_grid={"knn__n_neighbors":[3,5,7]},
            cv=CV, scoring="neg_mean_squared_error", n_jobs=-1
        ),
        "SVR": GridSearchCV(
            Pipeline([("scaler", StandardScaler()), ("svr", SVR())]),
            param_grid={"svr__C":[3.0,10.0], "svr__epsilon":[0.1,0.2], "svr__kernel":["rbf"]},
            cv=CV, scoring="neg_mean_squared_error", n_jobs=-1
        ),
    }
    return models

def main():
    out_dir = Path("noleak_outputs_all"); out_dir.mkdir(exist_ok=True)
    df = load_data()

    base_features = ["Relative_Compactness","Surface_Area","Wall_Area","Roof_Area",
                     "Overall_Height","Orientation","Glazing_Area","Glazing_Area_Distribution"]

    targets = {
        "Heating_Load": df["Heating_Load"],
        "Cooling_Load": df["Cooling_Load"]
    }
    X = df[base_features].copy()  # ★ 서로의 LOAD 절대 미포함 (누수 방지)

    models = build_models()

    rows = []
    for tname, y in targets.items():
        for mname, m in models.items():
            cv_mse, cv_r2, ho_mse, ho_r2, est = evaluate_model(m, X, y)
            rows.append({
                "Target": tname, "Model": mname,
                "CV_MSE": cv_mse, "CV_R2": cv_r2,
                "Holdout_MSE": ho_mse, "Holdout_R2": ho_r2,
                "BestParams": (m.best_params_ if isinstance(m, GridSearchCV) else {})
            })

            # 트리 중요도 저장(가능한 모델만)
            final_est = est
            if isinstance(final_est, GridSearchCV):
                final_est = final_est.best_estimator_
            if hasattr(final_est, "feature_importances_"):
                imps = pd.Series(final_est.feature_importances_, index=base_features).sort_values(ascending=False)
                imps.to_csv(out_dir / f"feature_importance_{tname}_{mname}.csv", encoding="utf-8", index=True)

    out = (pd.DataFrame(rows)
             .sort_values(["Target","CV_R2"], ascending=[True, False])
             .reset_index(drop=True))
    print("\n=== No-Leak Model Comparison (5-Fold CV + Holdout) ===")
    print(out.to_string(index=False))
    out.to_csv(out_dir / "noleak_model_comparison.csv", index=False)

if __name__ == "__main__":
    main()

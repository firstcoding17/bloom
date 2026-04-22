import pandas as pd
import numpy as np
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import GradientBoostingRegressor

RANDOM_SEED = 42
CV = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

def load_data():
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00242/ENB2012_data.xlsx"
    df = pd.read_excel(url)
    df.columns = ["Relative_Compactness","Surface_Area","Wall_Area","Roof_Area",
                  "Overall_Height","Orientation","Glazing_Area","Glazing_Area_Distribution",
                  "Heating_Load","Cooling_Load"]
    return df

def eval_cv(estimator, X, y):
    scores = cross_validate(
        estimator, X, y, cv=CV,
        scoring={"mse":"neg_mean_squared_error","r2":"r2"},
        n_jobs=-1, return_train_score=False
    )
    mse, r2 = -scores["test_mse"].mean(), scores["test_r2"].mean()
    return mse, r2

def eval_holdout(estimator, X, y):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=RANDOM_SEED)
    est = estimator.fit(Xtr, ytr)
    pred = est.predict(Xte)
    mse = ((yte - pred)**2).mean()
    r2 = 1 - ((yte - pred)**2).sum() / ((yte - yte.mean())**2).sum()
    return mse, r2

def main():
    df = load_data()
    X_base = df.iloc[:, :8]  # 8개 독립변수
    yH = df["Heating_Load"]
    yC = df["Cooling_Load"]

    # 모델들
    models = {
        "OLS": LinearRegression(),
        "Ridge": Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=0.1, random_state=RANDOM_SEED))]),
        "GBR": GradientBoostingRegressor(learning_rate=0.1, max_depth=3, n_estimators=400, random_state=RANDOM_SEED),
    }

    rows = []
    # 시나리오 A: 정상(누수 없음)
    scenarios = [
        ("NoLeak_H->X", X_base, yH),
        ("NoLeak_C->X", X_base, yC),
        # 시나리오 B: 의도적 누수(반대 타깃을 피처에 포함)
        ("Leak_H_uses_C", pd.concat([X_base, yC], axis=1), yH),
        ("Leak_C_uses_H", pd.concat([X_base, yH], axis=1), yC),
    ]

    for scen_name, X, y in scenarios:
        for mname, model in models.items():
            mse_cv, r2_cv = eval_cv(model, X, y)
            mse_ho, r2_ho = eval_holdout(model, X, y)
            rows.append({
                "Scenario": scen_name,
                "Model": mname,
                "CV_MSE": mse_cv, "CV_R2": r2_cv,
                "Holdout_MSE": mse_ho, "Holdout_R2": r2_ho,
                "n_features": X.shape[1]
            })

    out = pd.DataFrame(rows).sort_values(["Scenario","Model"]).reset_index(drop=True)
    print("\n=== Leakage vs No-Leakage Comparison ===")
    print(out.to_string(index=False))

    # 참고: 노이즈 민감도 간단 체크(정상 시나리오만)
    noise_rows = []
    for target_name, y in [("Heating_Load", yH), ("Cooling_Load", yC)]:
        X = X_base.values
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=RANDOM_SEED)
        gbr = GradientBoostingRegressor(learning_rate=0.1, max_depth=3, n_estimators=400, random_state=RANDOM_SEED)
        gbr.fit(Xtr, ytr)
        pred = gbr.predict(Xte)
        mse0 = ((yte - pred)**2).mean()
        r20 = 1 - ((yte - pred)**2).sum() / ((yte - yte.mean())**2).sum()

        # ±5% 노이즈
        Xtr_n = Xtr * (1 + np.random.normal(0, 0.05, Xtr.shape))
        Xte_n = Xte * (1 + np.random.normal(0, 0.05, Xte.shape))
        gbr2 = GradientBoostingRegressor(learning_rate=0.1, max_depth=3, n_estimators=400, random_state=RANDOM_SEED)
        gbr2.fit(Xtr_n, ytr)
        pred_n = gbr2.predict(Xte_n)
        mse1 = ((yte - pred_n)**2).mean()
        r21 = 1 - ((yte - pred_n)**2).sum() / ((yte - yte.mean())**2).sum()

        noise_rows.append({"Target": target_name, "MSE_orig": mse0, "R2_orig": r20, "MSE_noise": mse1, "R2_noise": r21})

    print("\n=== Noise Sensitivity (No-Leakage, GBR) ===")
    print(pd.DataFrame(noise_rows).to_string(index=False))

if __name__ == "__main__":
    main()

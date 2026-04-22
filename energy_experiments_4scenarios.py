import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

from sklearn.model_selection import KFold, train_test_split, cross_validate
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# ===================== #
#   실험 파라미터 설정   #
# ===================== #
RANDOM_SEED = 42
CV = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

# 실험 대상 타깃
TARGETS = ["Heating_Load", "Cooling_Load"]

# 기본 피처(서로의 LOAD 절대 미포함: 누수 금지)
BASE_FEATURES = [
    "Relative_Compactness","Surface_Area","Wall_Area","Roof_Area",
    "Overall_Height","Orientation","Glazing_Area","Glazing_Area_Distribution"
]

# 모델(GBR 고정: 성능/중요도 활용에 적합)
GBR_PARAMS = dict(n_estimators=400, learning_rate=0.1, max_depth=3, random_state=RANDOM_SEED)

# 노이즈 수준들(± 비율, 예: 0.0=원본, 0.05=±5%) - 시나리오 2/4에서 그래프용
NOISE_LEVELS = [0.0, 0.02, 0.05, 0.10]

# 중요 변수 Top-N 후보들(시나리오 3/4에서 평가)
TOPN_LIST = [3, 5, 8]

# 출력 폴더
OUTDIR = Path("exp4_outputs")
OUTDIR.mkdir(exist_ok=True)

# ===================== #
#     공용 유틸 함수     #
# ===================== #
def load_data():
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00242/ENB2012_data.xlsx"
    df = pd.read_excel(url)
    df.columns = ["Relative_Compactness","Surface_Area","Wall_Area","Roof_Area",
                  "Overall_Height","Orientation","Glazing_Area","Glazing_Area_Distribution",
                  "Heating_Load","Cooling_Load"]
    return df

def build_model():
    # 스케일링 필요 X (GBR는 트리 기반)지만 일관성 위해 파이프라인 가능
    model = GradientBoostingRegressor(**GBR_PARAMS)
    return model

def evaluate(estimator, X, y, label=""):
    # 5-Fold CV
    scores = cross_validate(
        estimator, X, y, cv=CV,
        scoring={"mse":"neg_mean_squared_error", "r2":"r2"},
        n_jobs=-1, return_train_score=False
    )
    cv_mse = -scores["test_mse"].mean()
    cv_r2  = scores["test_r2"].mean()

    # Holdout
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=RANDOM_SEED)
    estimator.fit(Xtr, ytr)
    pred = estimator.predict(Xte)
    ho_mse = mean_squared_error(yte, pred)
    ho_r2  = r2_score(yte, pred)

    row = dict(Label=label, CV_MSE=cv_mse, CV_R2=cv_r2, Holdout_MSE=ho_mse, Holdout_R2=ho_r2)
    return row, estimator

def inject_noise(X, noise_ratio, rng):
    # 입력 X에 각 원소별로 N(0, noise_ratio) 비율 노이즈 곱
    # X' = X * (1 + eps), eps ~ N(0, noise_ratio)
    if noise_ratio == 0.0:
        return X.copy()
    noise = rng.normal(0.0, noise_ratio, size=X.shape)
    return X * (1.0 + noise)

def topn_features(estimator, feature_names, topn):
    # GBR feature_importances_ 기반으로 상위 N개 선택
    importances = estimator.feature_importances_
    s = pd.Series(importances, index=feature_names).sort_values(ascending=False)
    return list(s.head(topn).index), s

# ===================== #
#    시나리오 실행들     #
# ===================== #
def scenario1_no_leak(df):
    """
    1) 각 load 예측 시 서로의 load 미포함 (기본)
    """
    rows = []
    for tgt in TARGETS:
        X = df[BASE_FEATURES].copy()
        y = df[tgt].copy()
        model = build_model()
        row, fitted = evaluate(model, X, y, label=f"S1_NoLeak_{tgt}")
        rows.append(row)

        # 중요도 저장
        imps = pd.Series(fitted.feature_importances_, index=BASE_FEATURES).sort_values(ascending=False)
        imps.to_csv(OUTDIR / f"feature_importance_S1_{tgt}.csv", encoding="utf-8")
    res = pd.DataFrame(rows)
    res.to_csv(OUTDIR / "scenario1_results.csv", index=False)
    print("[S1] Done.")
    return res

def scenario2_noise_graph(df):
    """
    2) 1번 + 노이즈 주입 그래프 (noise_levels 각각에 대해 Holdout R²/MSE 추적)
    """
    rows = []
    rng = np.random.default_rng(RANDOM_SEED)
    for tgt in TARGETS:
        X = df[BASE_FEATURES].copy().values
        y = df[tgt].copy().values

        noise_records = []
        for nz in NOISE_LEVELS:
            # holdout 기준으로 동일 분할에 노이즈만 주입(Train/Test 각각)
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=RANDOM_SEED)
            Xtr_n = inject_noise(Xtr, nz, rng)
            Xte_n = inject_noise(Xte, nz, rng)

            model = build_model()
            model.fit(Xtr_n, ytr)
            pred = model.predict(Xte_n)
            mse = mean_squared_error(yte, pred)
            r2  = r2_score(yte, pred)

            noise_records.append(dict(Target=tgt, Noise=nz, Holdout_MSE=mse, Holdout_R2=r2))
            rows.append(dict(Label=f"S2_Noise_{tgt}", Noise=nz, Holdout_MSE=mse, Holdout_R2=r2))

        # 그래프 저장
        df_plot = pd.DataFrame(noise_records).sort_values("Noise")
        plt.figure()
        plt.plot(df_plot["Noise"], df_plot["Holdout_R2"], marker="o")
        plt.xlabel("Noise (std ratio)")
        plt.ylabel("Holdout R^2")
        plt.title(f"S2 Noise Sensitivity — {tgt}")
        plt.grid(True)
        plt.savefig(OUTDIR / f"s2_noise_r2_{tgt}.png", bbox_inches="tight")
        plt.close()

        plt.figure()
        plt.plot(df_plot["Noise"], df_plot["Holdout_MSE"], marker="o")
        plt.xlabel("Noise (std ratio)")
        plt.ylabel("Holdout MSE")
        plt.title(f"S2 Noise Sensitivity — {tgt}")
        plt.grid(True)
        plt.savefig(OUTDIR / f"s2_noise_mse_{tgt}.png", bbox_inches="tight")
        plt.close()

    res = pd.DataFrame(rows)
    res.to_csv(OUTDIR / "scenario2_noise_results.csv", index=False)
    print("[S2] Done.")
    return res

def scenario3_topn(df):
    """
    3) 1번 + 중요 변수 상위 N개만 사용
    - 먼저 전체 피처로 적합해 중요도 산출 → TopN만 남기고 재평가
    """
    rows = []
    for tgt in TARGETS:
        X_full = df[BASE_FEATURES].copy()
        y = df[tgt].copy()

        # 전체 피처로 1차 적합하여 중요도 산출
        base_model = build_model()
        base_model.fit(X_full, y)
        top_list_by_n = {}
        for n in TOPN_LIST:
            topn, imp_series = topn_features(base_model, BASE_FEATURES, n)
            top_list_by_n[n] = topn
            # 선택 피처로 재평가
            X_top = X_full[topn].copy()
            row, _ = evaluate(build_model(), X_top, y, label=f"S3_Top{n}_{tgt}")
            row["TopN"] = n
            row["SelectedFeatures"] = "|".join(topn)
            rows.append(row)

        # 중요도 저장
        imp_series.sort_values(ascending=False).to_csv(OUTDIR / f"feature_importance_S3_{tgt}.csv", encoding="utf-8")

    res = pd.DataFrame(rows)
    res.to_csv(OUTDIR / "scenario3_topn_results.csv", index=False)
    print("[S3] Done.")
    return res

def scenario4_topn_plus_noise(df):
    """
    4) 1번 + 2번 + 3번 (TopN 피처만 사용 + 노이즈 주입)
    - 각 타깃에 대해 S3에서 성능이 가장 좋았던 TopN 조합을 선택 → 그 피처로 노이즈 그래프
    """
    # 우선 S3 결과를 읽거나, 필요 시 바로 생성
    s3_path = OUTDIR / "scenario3_topn_results.csv"
    if not s3_path.exists():
        scenario3_topn(df)
    s3 = pd.read_csv(s3_path)

    rows = []
    rng = np.random.default_rng(RANDOM_SEED)

    for tgt in TARGETS:
        # 해당 타깃에서 Holdout_R2가 가장 높은 TopN 조합 선택
        s3_tgt = s3[s3["Label"].str.contains(tgt)].sort_values("Holdout_R2", ascending=False)
        best = s3_tgt.iloc[0]
        best_features = best["SelectedFeatures"].split("|")
        best_n = int(best["TopN"])

        X = df[best_features].copy().values
        y = df[tgt].copy().values

        # 노이즈 그래프 작성
        noise_records = []
        for nz in NOISE_LEVELS:
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=RANDOM_SEED)
            Xtr_n = inject_noise(Xtr, nz, rng)
            Xte_n = inject_noise(Xte, nz, rng)

            model = build_model()
            model.fit(Xtr_n, ytr)
            pred = model.predict(Xte_n)
            mse = mean_squared_error(yte, pred)
            r2  = r2_score(yte, pred)

            noise_records.append(dict(Target=tgt, TopN=best_n, Noise=nz, Holdout_MSE=mse, Holdout_R2=r2))
            rows.append(dict(Label=f"S4_Top{best_n}_Noise_{tgt}", TopN=best_n, Noise=nz, Holdout_MSE=mse, Holdout_R2=r2))

        df_plot = pd.DataFrame(noise_records).sort_values("Noise")
        plt.figure()
        plt.plot(df_plot["Noise"], df_plot["Holdout_R2"], marker="o")
        plt.xlabel("Noise (std ratio)")
        plt.ylabel("Holdout R^2")
        plt.title(f"S4 Top{best_n} Noise — {tgt}")
        plt.grid(True)
        plt.savefig(OUTDIR / f"s4_top{best_n}_noise_r2_{tgt}.png", bbox_inches="tight")
        plt.close()

        plt.figure()
        plt.plot(df_plot["Noise"], df_plot["Holdout_MSE"], marker="o")
        plt.xlabel("Noise (std ratio)")
        plt.ylabel("Holdout MSE")
        plt.title(f"S4 Top{best_n} Noise — {tgt}")
        plt.grid(True)
        plt.savefig(OUTDIR / f"s4_top{best_n}_noise_mse_{tgt}.png", bbox_inches="tight")
        plt.close()

    res = pd.DataFrame(rows)
    res.to_csv(OUTDIR / "scenario4_topn_noise_results.csv", index=False)
    print("[S4] Done.")
    return res

# ===================== #
#         메인           #
# ===================== #
def main():
    df = load_data()

    print("▶ S1: No-Leak Baseline")
    s1 = scenario1_no_leak(df)

    print("▶ S2: Noise Injection Graphs")
    s2 = scenario2_noise_graph(df)

    print("▶ S3: Top-N Features Only")
    s3 = scenario3_topn(df)

    print("▶ S4: Top-N + Noise")
    s4 = scenario4_topn_plus_noise(df)

    # 요약 안내
    print("\n=== Outputs ===")
    for p in OUTDIR.glob("*"):
        print(" -", p)

if __name__ == "__main__":
    main()

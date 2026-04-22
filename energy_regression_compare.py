import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# 1. 데이터 불러오기
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00242/ENB2012_data.xlsx"
df = pd.read_excel(url)

# 2. 컬럼명 정리
df.columns = ["Relative_Compactness", "Surface_Area", "Wall_Area", "Roof_Area",
              "Overall_Height", "Orientation", "Glazing_Area", "Glazing_Area_Distribution",
              "Heating_Load", "Cooling_Load"]

# 3. 상관계수 히트맵
plt.figure(figsize=(10, 8))
corr_matrix = df.corr()
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Feature Correlation Matrix")
plt.show()

# 4. 두 타겟 변수에 대해 비교
targets = ["Heating_Load", "Cooling_Load"]
models = {
    "OLS": LinearRegression(),
    "Ridge": Ridge(alpha=1.0, random_state=42),
    "Lasso": Lasso(alpha=0.01, random_state=42, max_iter=10000)
}

results = []

for target in targets:
    X = df.iloc[:, 0:8]  # X1~X8
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    for model_name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        results.append({
            "Target": target,
            "Model": model_name,
            "MSE": mse,
            "R²": r2
        })

        # 회귀 계수 출력
        print(f"\n[{target}] {model_name}")
        print("회귀 계수:", model.coef_)
        print("절편:", model.intercept_)
        print("MSE:", mse)
        print("R²:", r2)

        # 실제 vs 예측 시각화
        plt.figure(figsize=(6, 6))
        plt.scatter(y_test, y_pred, alpha=0.7)
        plt.xlabel(f"Actual {target}")
        plt.ylabel(f"Predicted {target}")
        plt.title(f"{target} - {model_name}")
        plt.plot([y_test.min(), y_test.max()],
                 [y_test.min(), y_test.max()], 'r--', lw=2)
        plt.show()

# 5. 성능 비교표
df_results = pd.DataFrame(results)
print("\n=== 성능 비교표 ===")
print(df_results)

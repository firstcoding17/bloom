import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# 1. 데이터 불러오기
# URL로 직접 불러오려면 raw 파일 링크를 사용해야 함
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00242/ENB2012_data.xlsx"
df = pd.read_excel(url)

# 2. 컬럼명 정리 (원본은 스페이스 포함 가능)
df.columns = ["Relative_Compactness", "Surface_Area", "Wall_Area", "Roof_Area",
              "Overall_Height", "Orientation", "Glazing_Area", "Glazing_Area_Distribution",
              "Heating_Load", "Cooling_Load"]

print("데이터 샘플:")
print(df.head())

# 3. 상관계수 히트맵
plt.figure(figsize=(10, 8))
corr_matrix = df.corr()
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Feature Correlation Matrix")
plt.show()

# 4. 회귀식 준비 (예: Heating_Load 예측)
X = df.iloc[:, 0:8]   # X1~X8
y = df["Heating_Load"]  # Y1

# 5. 데이터 분할
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. 모델 학습 (단순 OLS)
model = LinearRegression()
model.fit(X_train, y_train)

# 7. 예측
y_pred = model.predict(X_test)

# 8. 결과 출력
print("\n회귀 계수:", model.coef_)
print("절편:", model.intercept_)
print("MSE:", mean_squared_error(y_test, y_pred))
print("R²:", r2_score(y_test, y_pred))

# 9. 예측 vs 실제값 비교 그래프
plt.figure(figsize=(6, 6))
plt.scatter(y_test, y_pred, alpha=0.7)
plt.xlabel("Actual Heating Load")
plt.ylabel("Predicted Heating Load")
plt.title("Actual vs Predicted")
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()], 'r--', lw=2)
plt.show()

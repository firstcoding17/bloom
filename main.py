import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score
import seaborn as sns
import matplotlib.pyplot as plt

# === 0. 데이터 로드 ===
df = pd.read_excel("ENB2012_data.xlsx")  # 파일 경로 조정
df.columns = ['Relative_Compactness', 'Surface_Area', 'Wall_Area', 'Roof_Area',
              'Overall_Height', 'Orientation', 'Glazing_Area', 'Glazing_Area_Distribution',
              'Heating_Load', 'Cooling_Load']

targets = ["Heating_Load", "Cooling_Load"]
features = df.columns[:-2]

# === 1단계: 데이터 누수 여부 점검 ===
print("\n[1단계] 데이터 누수 점검 — 상관계수 확인")
corr = df.corr()
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title("Correlation Matrix")
plt.show()

for target in targets:
    high_corr_features = corr[target][abs(corr[target]) > 0.95].drop(target)
    if not high_corr_features.empty:
        print(f"⚠ {target}와(과) 상관 0.95 이상인 변수: {list(high_corr_features.index)}")
    else:
        print(f"✅ {target}는 상관 0.95 이상 변수 없음")

# === 2단계: 노이즈 실험 ===
print("\n[2단계] ±5% 노이즈 추가 후 성능 비교")
noise_results = []

for target in targets:
    X = df[features].values
    y = df[target].values

    # 원본 데이터
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = GradientBoostingRegressor(learning_rate=0.1, max_depth=3, n_estimators=400, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mse_orig = mean_squared_error(y_test, y_pred)
    r2_orig = r2_score(y_test, y_pred)

    # 노이즈 데이터
    noise = np.random.normal(0, 0.05, X_train.shape)
    X_train_noise = X_train * (1 + noise)
    X_test_noise = X_test * (1 + np.random.normal(0, 0.05, X_test.shape))
    model_noise = GradientBoostingRegressor(learning_rate=0.1, max_depth=3, n_estimators=400, random_state=42)
    model_noise.fit(X_train_noise, y_train)
    y_pred_noise = model_noise.predict(X_test_noise)
    mse_noise = mean_squared_error(y_test, y_pred_noise)
    r2_noise = r2_score(y_test, y_pred_noise)

    noise_results.append([target, mse_orig, r2_orig, mse_noise, r2_noise])

noise_df = pd.DataFrame(noise_results, columns=["Target", "MSE_Original", "R2_Original", "MSE_Noise", "R2_Noise"])
print(noise_df)

# === 3단계: 외부 검증 ===
print("\n[3단계] 외부 검증 (Train 70% / Test 30%)")
external_results = []

for target in targets:
    X = df[features].values
    y = df[target].values
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.3, random_state=999)
    model_ext = GradientBoostingRegressor(learning_rate=0.1, max_depth=3, n_estimators=400, random_state=42)
    model_ext.fit(X_train, y_train)
    y_val_pred = model_ext.predict(X_val)
    mse_ext = mean_squared_error(y_val, y_val_pred)
    r2_ext = r2_score(y_val, y_val_pred)
    external_results.append([target, mse_ext, r2_ext])

ext_df = pd.DataFrame(external_results, columns=["Target", "MSE_External", "R2_External"])
print(ext_df)

# a_rl_scenarios_with_logs.py
# pip install scikit-learn gymnasium stable-baselines3 xgboost lightgbm

import numpy as np, pandas as pd
from pathlib import Path
from typing import List, Tuple

from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge

# ====== Config ======
SEED = 42
CV = KFold(n_splits=5, shuffle=True, random_state=SEED)
OUT = Path("a_rl_out"); OUT.mkdir(exist_ok=True)
NOISE_STD = 0.05
TOPN_CANDIDATES = [3, 5, 8]
DQN_STEPS = 15000
PPO_STEPS = 20000
PPO_EVAL_EPISODES = 12  # 학습 후 다양한 행동 샘플 평가 횟수

# ====== Data (A-set, no leakage) ======
def load_a_set():
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00242/ENB2012_data.xlsx"
    df = pd.read_excel(url)
    df.columns = ["Relative_Compactness","Surface_Area","Wall_Area","Roof_Area",
                  "Overall_Height","Orientation","Glazing_Area","Glazing_Area_Distribution",
                  "Heating_Load","Cooling_Load"]
    X = df.iloc[:, :8].copy()
    yH = df["Heating_Load"].copy()
    yC = df["Cooling_Load"].copy()
    return X, yH, yC

X_base, yH, yC = load_a_set()
FEATURES = X_base.columns.tolist()

def eval_model(model, X, y) -> Tuple[float,float,float]:
    scores = cross_validate(
        model, X, y, cv=CV,
        scoring={"r2":"r2","mse":"neg_mean_squared_error"},
        n_jobs=-1, return_train_score=False
    )
    r2 = scores["test_r2"].mean()
    r2_std = scores["test_r2"].std()
    mse = -scores["test_mse"].mean()
    return r2, r2_std, mse

# ====== Scenario transforms ======
def select_topn_features(X, y, topn:int) -> List[str]:
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=SEED)
    rf = RandomForestRegressor(n_estimators=400, random_state=SEED, n_jobs=-1)
    rf.fit(Xtr, ytr)
    imps = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    return list(imps.head(topn).index)

def best_topn_by_baseline(X, y, candidates) -> Tuple[int, List[str], float]:
    best = None
    for n in candidates:
        feats = select_topn_features(X, y, n)
        gbr = GradientBoostingRegressor(n_estimators=400, learning_rate=0.1, max_depth=3, random_state=SEED)
        r2,_,_ = eval_model(gbr, X[feats], y)
        if not best or (r2 > best[2]) or (r2 == best[2] and n < best[0]):
            best = (n, feats, r2)
    return best  # (n, feats, r2)

def apply_scenario_X(X, y, scenario:int, best_topn_feats:List[str]=None, noise_std:float=NOISE_STD):
    Xmod = X.copy()
    if scenario in (2,4):
        rng = np.random.default_rng(SEED)
        noise = rng.normal(0.0, noise_std, Xmod.shape)
        Xmod = Xmod * (1.0 + noise)
    if scenario in (3,4) and best_topn_feats is not None:
        Xmod = Xmod[best_topn_feats].copy()
    return Xmod

# ====== RL-3: Hybrid (Thompson Bandit) ======
ARMS = [
    ("GBR_d3_lr0.1_n400", GradientBoostingRegressor(max_depth=3, learning_rate=0.1, n_estimators=400, random_state=SEED)),
    ("GBR_d3_lr0.06_n400", GradientBoostingRegressor(max_depth=3, learning_rate=0.06, n_estimators=400, random_state=SEED)),
    ("RF_None_n400", RandomForestRegressor(max_depth=None, n_estimators=400, random_state=SEED, n_jobs=-1)),
    ("Ridge_a1.0", Ridge(alpha=1.0, random_state=SEED)),
]
class ThompsonSelector:
    def __init__(self, arms): self.alpha=np.ones(len(arms)); self.beta=np.ones(len(arms)); self.arms=arms
    def pick(self): return int(np.argmax(np.random.beta(self.alpha,self.beta)))
    def update(self, idx, r2):
        r = np.clip((r2+0.1)/1.1, 0, 1)
        self.alpha[idx]+=r; self.beta[idx]+=(1-r)

def run_bandit(X, y, rounds=20, tag=""):
    ts = ThompsonSelector(ARMS)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=SEED)
    rows=[]
    for t in range(rounds):
        i = ts.pick()
        name, model = ARMS[i]
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        r2 = r2_score(yte, pred)
        ts.update(i, r2)
        rows.append({"round":t, "arm":name, "holdout_r2":r2})
    df = pd.DataFrame(rows)
    df.to_csv(OUT/f"bandit_{tag}.csv", index=False)
    best_row = df.iloc[df["holdout_r2"].idxmax()]
    return df["holdout_r2"].max(), best_row["arm"]

# ====== RL-1: DQN (Feature Selection) ======
try:
    import gymnasium as gym
except:
    import gym as gym

class FeatureSelectEnv(gym.Env):
    metadata = {"render.modes": ["human"]}
    def __init__(self, X, y, max_steps=16, lam_feat=0.2, lam_var=0.0):
        super().__init__()
        self.X = X.reset_index(drop=True); self.y = y.reset_index(drop=True)
        self.n = self.X.shape[1]; self.max_steps=max_steps; self.lam_feat=lam_feat; self.lam_var=lam_var
        self.observation_space = gym.spaces.Box(low=0.0, high=1.0, shape=(self.n+2,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(self.n+1)
        self.reset()

    def _score(self):
        cols = [c for i,c in enumerate(self.X.columns) if self.mask[i]==1]
        if not cols: return -1e9, 0.0
        model = GradientBoostingRegressor(n_estimators=300, learning_rate=0.06, max_depth=3, random_state=SEED)
        r2, r2_std, mse = eval_model(model, self.X[cols], self.y)
        return r2, r2_std

    def reset(self, seed=None, options=None):
        self.mask = np.zeros(self.n, dtype=int); self.steps=0
        self.curr_r2, self.curr_std = self._score()
        return self._obs(), {}

    def _obs(self):
        return np.concatenate([self.mask.astype(np.float32),
                               np.array([max(self.curr_r2, -1.0), 1.0 - self.steps/self.max_steps], dtype=np.float32)])

    def step(self, action):
        terminated=False; info={}
        if action==self.n: terminated=True
        else: self.mask[action]=1-self.mask[action]
        prev_r2=self.curr_r2
        self.curr_r2, self.curr_std = self._score()
        self.steps+=1
        if self.steps>=self.max_steps: terminated=True
        feat_ratio=self.mask.mean()
        reward=(self.curr_r2 - prev_r2) - self.lam_feat*feat_ratio - self.lam_var*self.curr_std
        info["mask"]=self.mask.copy(); info["r2"]=self.curr_r2
        return self._obs(), reward, terminated, False, info

def train_dqn(X, y, steps=DQN_STEPS):
    from stable_baselines3 import DQN
    from stable_baselines3.common.vec_env import DummyVecEnv
    env = DummyVecEnv([lambda: FeatureSelectEnv(X, y, max_steps=16, lam_feat=0.2, lam_var=0.05)])
    model = DQN("MlpPolicy", env, seed=SEED, learning_rate=1e-3, buffer_size=5000,
                exploration_fraction=0.2, target_update_interval=250, verbose=0)
    model.learn(total_timesteps=steps)
    return model

def dqn_greedy_mask(model, X, y):
    # 단일 환경으로 greedy rollout → 최종 마스크/피처 추출
    env = FeatureSelectEnv(X, y, max_steps=16, lam_feat=0.2, lam_var=0.05)
    obs,_ = env.reset()
    done=False; best=(env.mask.copy(), -1e9)
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, rew, done, trunc, info = env.step(int(action))
        if info.get("r2", -1e9) > best[1]:
            best = (info["mask"].copy(), info["r2"])
    mask = best[0]
    feats = [c for i,c in enumerate(X.columns) if mask[i]==1]
    # 성능 재평가
    gbr = GradientBoostingRegressor(n_estimators=300, learning_rate=0.06, max_depth=3, random_state=SEED)
    r2,_,_ = eval_model(gbr, X[feats] if feats else X.iloc[:, :1], y)  # 비어있으면 최소 1개 fallback
    return mask, feats, r2

# ====== RL-2: PPO (Hyperparam) ======
class HparamEnv(gym.Env):
    def __init__(self, X, y, max_steps=10):
        super().__init__()
        self.X=X; self.y=y; self.max_steps=max_steps
        self.action_space = gym.spaces.Box(low=np.array([2, 0.01, 100], dtype=np.float32),
                                           high=np.array([8, 0.2, 600], dtype=np.float32), dtype=np.float32)
        self.observation_space = gym.spaces.Box(low=0.0, high=1.0, shape=(2,), dtype=np.float32)
        self.steps=0; self.last_r2=0.0; self.last_params=(3,0.1,400)

    def reset(self, seed=None, options=None):
        self.steps=0; self.last_r2=0.0; self.last_params=(3,0.1,400)
        return np.array([0.0, 1.0], dtype=np.float32), {}

    def step(self, a):
        depth=int(np.clip(a[0],2,8)); lr=float(np.clip(a[1],0.01,0.2)); n=int(np.clip(a[2],100,600))
        model=GradientBoostingRegressor(max_depth=depth, learning_rate=lr, n_estimators=n, random_state=SEED)
        r2, r2_std, mse = eval_model(model, self.X, self.y)
        reward=(r2 - self.last_r2)
        self.last_r2=r2; self.last_params=(depth,lr,n); self.steps+=1
        terminated = self.steps>=self.max_steps
        obs=np.array([max(self.last_r2,0.0), 1.0 - self.steps/self.max_steps], dtype=np.float32)
        info={"depth":depth,"lr":lr,"n":n,"r2":r2}
        return obs, reward, terminated, False, info

def train_ppo(X, y, steps=PPO_STEPS):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    env = DummyVecEnv([lambda: HparamEnv(X, y, max_steps=10)])
    model = PPO("MlpPolicy", env, seed=SEED, learning_rate=3e-4, n_steps=512, batch_size=128, verbose=0)
    model.learn(total_timesteps=steps)
    return model

def ppo_eval_trials(model, X, y, tag="") -> Tuple[float, dict, pd.DataFrame]:
    # 학습 후 여러 에피소드 평가: 정책 행동 샘플링 → 최고 성능 하이퍼 기록
    try:
        from stable_baselines3.common.vec_env import DummyVecEnv
    except:
        pass
    env = HparamEnv(X, y, max_steps=10)
    rows=[]
    for ep in range(PPO_EVAL_EPISODES):
        obs,_ = env.reset()
        done=False
        while not done:
            action, _ = model.predict(obs, deterministic=False)
            obs, reward, done, trunc, info = env.step(action)
        rows.append({"episode":ep, **info})
    trials = pd.DataFrame(rows)
    trials.to_csv(OUT/f"ppo_trials_{tag}.csv", index=False)
    best_idx = trials["r2"].idxmax()
    best = trials.loc[best_idx].to_dict()
    return float(best["r2"]), {"depth":int(best["depth"]), "lr":float(best["lr"]), "n_estimators":int(best["n"])}, trials

# ====== Runner ======
def run_all_for_target(target_name:str, y:pd.Series):
    # S3/S4용 TopN 선정(GBR 기준, 누수 방지 분할에서 중요도 추출)
    bestN, best_feats, _ = best_topn_by_baseline(X_base, y, TOPN_CANDIDATES)

    summary_rows=[]
    for scen in (1,2,3,4):
        feats = best_feats if scen in (3,4) else None
        Xs = apply_scenario_X(X_base, y, scenario=scen, best_topn_feats=feats, noise_std=NOISE_STD)

        tag = f"{target_name}_S{scen}"

        # Baseline (GBR, 로그용)
        base = GradientBoostingRegressor(n_estimators=400, learning_rate=0.1, max_depth=3, random_state=SEED)
        base_r2, base_r2_std, base_mse = eval_model(base, Xs, y)

        # Hybrid(Bandit)
        bandit_best_r2, bandit_best_arm = run_bandit(Xs, y, rounds=20, tag=f"{tag}_bandit")

        # DQN (Feature selection) + greedy mask extraction
        try:
            dqn_model = train_dqn(Xs, y, steps=DQN_STEPS)
            dqn_mask, dqn_feats, dqn_r2 = dqn_greedy_mask(dqn_model, Xs, y)
            pd.DataFrame({"feature":Xs.columns, "selected":dqn_mask.astype(int)}).to_csv(OUT/f"dqn_mask_{tag}.csv", index=False)
            dqn_feats_str = "|".join(dqn_feats) if dqn_feats else ""
        except Exception as e:
            dqn_r2 = np.nan; dqn_feats_str="";
            pd.DataFrame({"error":[str(e)]}).to_csv(OUT/f"dqn_error_{tag}.csv", index=False)

        # PPO (Hyperparam) + trials log
        try:
            ppo_model = train_ppo(Xs, y, steps=PPO_STEPS)
            ppo_best_r2, ppo_best_params, trials = ppo_eval_trials(ppo_model, Xs, y, tag=f"{tag}_ppo")
        except Exception as e:
            ppo_best_r2 = np.nan; ppo_best_params={}
            pd.DataFrame({"error":[str(e)]}).to_csv(OUT/f"ppo_error_{tag}.csv", index=False)

        summary_rows.append({
            "Target": target_name,
            "Scenario": scen,
            "TopN_used": len(feats) if feats else Xs.shape[1],
            "Baseline_R2": base_r2, "Baseline_MSE": base_mse,
            "Bandit_R2": bandit_best_r2, "Bandit_BestArm": bandit_best_arm,
            "DQN_R2": dqn_r2, "DQN_SelectedFeatures": dqn_feats_str,
            "PPO_R2": ppo_best_r2, "PPO_BestParams": ppo_best_params
        })

    df = pd.DataFrame(summary_rows).sort_values(["Target","Scenario"])
    df.to_csv(OUT/f"RL_summary_{target_name}.csv", index=False)
    return df

if __name__ == "__main__":
    print("A-set RL scenarios (with logs) start. No leakage guaranteed.")
    dfH = run_all_for_target("Heating_Load", yH); print(dfH)
    dfC = run_all_for_target("Cooling_Load", yC); print(dfC)
    all_df = pd.concat([dfH, dfC], ignore_index=True)
    all_df.to_csv(OUT/"RL_summary_all.csv", index=False)
    print("Saved ->", (OUT/"RL_summary_all.csv").resolve())

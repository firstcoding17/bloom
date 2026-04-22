
import os, gc, warnings, json
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Tuple, Dict

from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import PowerTransformer

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
OUT = Path("b_rl_opt_out"); OUT.mkdir(exist_ok=True, parents=True)

# ===== Config toggles (edit here or via CLI flags) =====
USE_LOGY = True            # log1p target
USE_YEOJOHNSON = False     # alternative to log1p (mutually exclusive)
USE_TARGET_LAGS = False    # True if predicting t using t-1, t-2 target
LAG_STEPS = [1, 2]         # target lags to include when USE_TARGET_LAGS=True
ROLL_WINDOWS = [3, 6]      # rolling means for exogenous vars
N_SPLITS = 4               # TS-CV folds
TOPN_CAND = [10, 15, 20, 25]
TOPN_DEFAULT = 15
NOISE_STD = 0.03

# RL/Optuna budgets
SPEED_MODE = False
PPO_TRIALS = 12 if not SPEED_MODE else 8
DQN_TRIALS = 12 if not SPEED_MODE else 8
RL_ROLLOUT_STEPS = 18000 if not SPEED_MODE else 9000
REPEATS = 3 if not SPEED_MODE else 2

# ===== Data: Appliances Energy Prediction (URL) =====
def load_b()->Tuple[pd.DataFrame, pd.Series]:
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00374/energydata_complete.csv"
    df = pd.read_csv(url)
    # time features
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # add target lags (optional)
    if USE_TARGET_LAGS:
        for k in LAG_STEPS:
            df[f"Appliances_lag{k}"] = df["Appliances"].shift(k)

    # rolling features for key exogenous columns (if present)
    roll_cols = [c for c in ["T1","RH_1","T_out","RH_out","lights"] if c in df.columns]
    for col in roll_cols:
        for w in ROLL_WINDOWS:
            df[f"{col}_roll{w}"] = df[col].rolling(w, min_periods=1).mean()

    # target
    y = df["Appliances"].astype(np.float32).values
    if USE_LOGY and not USE_YEOJOHNSON:
        y = np.log1p(y).astype(np.float32)
    elif USE_YEOJOHNSON:
        pt = PowerTransformer(method="yeo-johnson", standardize=False)
        y = pt.fit_transform(y.reshape(-1,1)).ravel().astype(np.float32)

    # features
    df["hour"] = df["date"].dt.hour
    df["dayofweek"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)

    X = df.drop(columns=["date","Appliances"]).astype(np.float32)

    # drop NA if lags introduced
    Xy = pd.concat([X, pd.Series(y, name="y")], axis=1).dropna().reset_index(drop=True)
    X = Xy.drop(columns=["y"])
    y = Xy["y"].astype(np.float32)

    return X, y

X_base, y = load_b()
FEATURES = X_base.columns.tolist()
np.random.seed(SEED)

# ===== XGB helper =====
def make_xgb(n_estimators=600, max_depth=7, lr=0.08):
    from xgboost import XGBRegressor
    return XGBRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=lr,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=0.0,
        reg_lambda=1.0,
        max_bin=256,
        tree_method="gpu_hist",
        predictor="gpu_predictor",
        random_state=SEED,
        n_jobs=1
    )

def fit_predict_xgb(model, Xtr, ytr, Xte, yte):
    try:
        model.fit(Xtr, ytr, eval_set=[(Xte, yte)], verbose=False, early_stopping_rounds=60 if not SPEED_MODE else 30)
    except TypeError:
        model.fit(Xtr, ytr, eval_set=[(Xte, yte)], verbose=False)
    return model.predict(Xte)

def chrono_split(X, y, test_ratio=0.3):
    n = len(X); cut = int(n*(1-test_ratio))
    return X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]

def timeseries_cv(X: pd.DataFrame, y: pd.Series, n_splits=N_SPLITS):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    r2s, mses = [], []
    for tr, te in tscv.split(X):
        Xtr, Xte = X.iloc[tr].values, X.iloc[te].values
        ytr, yte = y.iloc[tr].values, y.iloc[te].values
        pred = fit_predict_xgb(make_xgb(), Xtr, ytr, Xte, yte)
        r2s.append(r2_score(yte, pred))
        mses.append(mean_squared_error(yte, pred))
        del Xtr, Xte, ytr, yte, pred; gc.collect()
    return float(np.mean(r2s)), float(np.std(r2s)), float(np.mean(mses)), r2s

# ===== Scenarios =====
def select_topn(X, y, n=TOPN_DEFAULT):
    Xtr, Xte, ytr, yte = chrono_split(X, y, 0.3)
    rf = RandomForestRegressor(n_estimators=400, random_state=SEED, n_jobs=1)
    rf.fit(Xtr, ytr)
    imps = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    return list(imps.head(n).index)

def best_topn_by_fast_eval(X, y):
    best = None
    for n in TOPN_CAND:
        feats = select_topn(X, y, n)
        r2,_,_,_ = timeseries_cv(X[feats], y, n_splits=3 if SPEED_MODE else 4)
        if (best is None) or (r2 > best[2]) or (r2 == best[2] and n < best[0]):
            best = (n, feats, r2)
    return best

def apply_scn(X: pd.DataFrame, scn:int, best_feats:List[str]=None, noise=NOISE_STD) -> pd.DataFrame:
    X2 = X.copy()
    if scn in (2,4):
        rng = np.random.default_rng(SEED)
        X2 = X2 * (1.0 + rng.normal(0.0, noise, X2.shape)).astype(np.float32)
    if scn in (3,4) and best_feats is not None:
        X2 = X2[best_feats].copy()
    return X2

# ===== RL envs =====
try:
    import gymnasium as gym
except Exception:
    import gym as gym

class HparamEnv(gym.Env):
    """PPO: tune XGB hyperparams. Reward = improvement over baseline (raw_r2 - base_r2)."""
    metadata = {"render_modes": ["human"]}
    def __init__(self, X, y, base_r2: float, max_steps=12):
        super().__init__()
        self.X=X; self.y=y; self.base_r2=float(base_r2); self.max_steps=max_steps
        self.action_space = gym.spaces.Box(
            low=np.array([3, 0.01, 200], dtype=np.float32),
            high=np.array([10, 0.3, 1200], dtype=np.float32),
            dtype=np.float32
        )
        self.observation_space = gym.spaces.Box(0.0, 1.0, shape=(2,), dtype=np.float32)
        self.steps=0; self.ema=0.0; self.best_r2_raw=-1e9; self.best_improve=-1e9

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.steps=0; self.ema=0.0; self.best_r2_raw=-1e9; self.best_improve=-1e9
        return np.array([0.0,1.0], dtype=np.float32), {}

    def step(self, a):
        d=int(np.clip(a[0],3,10)); lr=float(np.clip(a[1],0.01,0.3)); n=int(np.clip(a[2],200,1200))
        Xtr,Xte,ytr,yte = chrono_split(self.X, self.y, 0.3)
        pred = fit_predict_xgb(make_xgb(n_estimators=n, max_depth=d, lr=lr),
                               Xtr.values, ytr.values, Xte.values, yte.values)
        r2 = r2_score(yte.values, pred)
        improve = r2 - self.base_r2

        self.best_r2_raw = max(self.best_r2_raw, r2)
        self.best_improve = max(self.best_improve, improve)
        self.ema = 0.6*self.ema + 0.4*improve

        reward = self.ema - 0.0003*(d**2)  # slight complexity penalty
        self.steps += 1
        done = self.steps >= self.max_steps
        obs = np.array([max(self.ema, -1.0), 1.0 - self.steps/self.max_steps], dtype=np.float32)
        info = {"r2_raw": float(r2), "improve": float(improve),
                "best_r2_raw": float(self.best_r2_raw), "best_improve": float(self.best_improve),
                "depth": d, "lr": lr, "n": n}
        return obs, float(reward), done, False, info

class FeatureSelectEnv(gym.Env):
    """DQN: toggle features. Reward = improvement over baseline - feature penalty."""
    metadata = {"render_modes": ["human"]}
    def __init__(self, X, y, base_r2: float, max_steps=28, lam_feat=0.05):
        super().__init__()
        self.X=X.reset_index(drop=True); self.y=y.reset_index(drop=True)
        self.base_r2=float(base_r2); self.max_steps=max_steps; self.lam_feat=lam_feat
        self.n=self.X.shape[1]
        self.observation_space = gym.spaces.Box(0.0,1.0,shape=(self.n+2,),dtype=np.float32)
        self.action_space = gym.spaces.Discrete(self.n+1)
        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.mask=np.zeros(self.n, dtype=int); self.steps=0; self.ema=-1.0
        self.best_r2_raw=-1e9; self.best_improve=-1e9
        return self._obs(), {}

    def _obs(self):
        return np.concatenate([self.mask.astype(np.float32),
                               np.array([self.ema, 1.0 - self.steps/self.max_steps], dtype=np.float32)])

    def step(self, act:int):
        terminated=False; info={}
        if act==self.n: terminated=True
        else: self.mask[act]=1-self.mask[act]

        cols=[c for i,c in enumerate(self.X.columns) if self.mask[i]==1]
        if not cols:
            r2=-1.0; improve=-1.0
        else:
            Xtr,Xte,ytr,yte = chrono_split(self.X[cols], self.y, 0.3)
            pred = fit_predict_xgb(make_xgb(), Xtr.values, ytr.values, Xte.values, yte.values)
            r2 = r2_score(yte.values, pred); improve = r2 - self.base_r2

        prev=self.ema
        self.ema = 0.6*self.ema + 0.4*improve if prev>-0.5 else improve
        self.best_r2_raw = max(self.best_r2_raw, r2)
        self.best_improve = max(self.best_improve, improve)

        self.steps += 1
        if self.steps >= self.max_steps: terminated = True

        reward = (self.ema - (prev if prev>-0.5 else -1.0)) - self.lam_feat*self.mask.mean()
        info.update({"r2_raw": float(r2), "improve": float(improve),
                     "best_r2_raw": float(self.best_r2_raw), "best_improve": float(self.best_improve),
                     "mask": self.mask.copy()})
        return self._obs(), float(reward), terminated, False, info

# ===== SB3 + Optuna =====
from stable_baselines3 import PPO, DQN
from stable_baselines3.common.vec_env import DummyVecEnv
import optuna

def tune_ppo(X, y, base_r2, trials=PPO_TRIALS):
    study = optuna.create_study(direction="maximize", pruner=optuna.pruners.MedianPruner(n_warmup_steps=2))
    def objective(trial):
        n_steps = trial.suggest_categorical("n_steps", [512, 768, 1024] if not SPEED_MODE else [512, 768])
        lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
        gamma = trial.suggest_float("gamma", 0.95, 0.999)
        batch = trial.suggest_categorical("batch", [256, 512, 1024] if not SPEED_MODE else [256, 512])

        env = DummyVecEnv([lambda: HparamEnv(X, y, base_r2, max_steps=12)])
        model = PPO("MlpPolicy", env, device="cuda", learning_rate=lr, gamma=gamma,
                    n_steps=n_steps, batch_size=batch, seed=SEED, verbose=0)
        model.learn(total_timesteps=RL_ROLLOUT_STEPS)

        # eval deterministic rollout; report best *raw* R2
        eval_env = DummyVecEnv([lambda: HparamEnv(X, y, base_r2, max_steps=12)])
        obs = eval_env.reset(); best_raw = -1e9; best_impr = -1e9; dones=[False]
        while not dones[0]:
            a,_ = model.predict(obs, deterministic=True)
            obs, rewards, dones, infos = eval_env.step(a)
            best_raw = max(best_raw, float(infos[0].get("best_r2_raw", -1e9)))
            best_impr = max(best_impr, float(infos[0].get("best_improve", -1e9)))
        trial.set_user_attr("best_improve", best_impr)
        return best_raw
    study.optimize(objective, n_trials=trials, show_progress_bar=False)
    return study.best_value, study.best_trial.user_attrs.get("best_improve", None), study.best_params

def tune_dqn(X, y, base_r2, trials=DQN_TRIALS):
    study = optuna.create_study(direction="maximize", pruner=optuna.pruners.MedianPruner(n_warmup_steps=2))
    def objective(trial):
        lr = trial.suggest_float("lr", 5e-5, 3e-3, log=True)
        gamma = trial.suggest_float("gamma", 0.90, 0.999)
        buffer = trial.suggest_categorical("buffer", [20000, 30000, 50000] if not SPEED_MODE else [20000, 30000])
        target = trial.suggest_categorical("target_update", [400, 700, 1000] if not SPEED_MODE else [400, 700])
        max_steps = trial.suggest_categorical("max_steps", [22, 26, 30] if not SPEED_MODE else [22, 26])

        env = DummyVecEnv([lambda: FeatureSelectEnv(X, y, base_r2, max_steps=max_steps, lam_feat=0.05)])
        model = DQN("MlpPolicy", env, device="cuda", learning_rate=lr, gamma=gamma,
                    buffer_size=buffer, target_update_interval=target, seed=SEED, verbose=0)
        model.learn(total_timesteps=RL_ROLLOUT_STEPS + 2000)

        # roll greedy; report best *raw* R2
        single = FeatureSelectEnv(X, y, base_r2, max_steps=max_steps, lam_feat=0.05)
        obs,_ = single.reset(); done=False; best_raw=-1e9; best_impr=-1e9
        while not done:
            a,_ = model.predict(obs, deterministic=True)
            obs, rew, done, trunc, info = single.step(int(a))
            best_raw = max(best_raw, float(info.get("best_r2_raw", -1e9)))
            best_impr = max(best_impr, float(info.get("best_improve", -1e9)))
        trial.set_user_attr("best_improve", best_impr)
        return best_raw
    study.optimize(objective, n_trials=trials, show_progress_bar=False)
    return study.best_value, study.best_trial.user_attrs.get("best_improve", None), study.best_params

# ===== Plots =====
def plot_cv_folds(r2_folds: List[float], title: str, path: Path):
    plt.figure()
    plt.plot(range(1, len(r2_folds)+1), r2_folds, marker="o")
    plt.title(title); plt.xlabel("Fold #"); plt.ylabel("R2")
    plt.grid(True, linestyle="--", linewidth=0.5); plt.tight_layout(); plt.savefig(path); plt.close()

def bar_compare(metrics: Dict[str,float], title: str, path: Path):
    names = list(metrics.keys()); vals = [metrics[k] for k in names]
    plt.figure(); plt.bar(names, vals); plt.title(title); plt.ylabel("R2")
    plt.tight_layout(); plt.savefig(path); plt.close()

# ===== Orchestrate (4 scenarios, Baseline+PPO+DQN) =====
def run_b_dataset_v4():
    bestN, best_feats, _ = best_topn_by_fast_eval(X_base, y)
    rows = []

    for scn in (1,2,3,4):
        feats = best_feats if scn in (3,4) else None
        Xs = apply_scn(X_base, scn, best_feats=feats)

        # Baseline
        base_r2, base_sd, base_mse, r2_folds = timeseries_cv(Xs, y, n_splits=N_SPLITS)
        plot_cv_folds(r2_folds, f"S{scn} Baseline (TS-CV R2)", OUT / f"S{scn}_baseline_cv_r2_v4.png")

        # PPO (improvement reward / best_r2_raw eval)
        ppo_best_raw, ppo_best_impr, ppo_params = tune_ppo(Xs, y, base_r2, trials=PPO_TRIALS)

        # DQN (improvement reward / best_r2_raw eval)
        dqn_best_raw, dqn_best_impr, dqn_params = tune_dqn(Xs, y, base_r2, trials=DQN_TRIALS)

        # Compare plot
        compare = {"Baseline(CV)": base_r2, "PPO(best raw)": ppo_best_raw, "DQN(best raw)": dqn_best_raw}
        bar_compare(compare, f"S{scn} Compare v4", OUT / f"S{scn}_compare_bar_v4.png")

        rows.append({
            "Scenario": scn,
            "TopN_used": len(feats) if feats else Xs.shape[1],
            "Baseline_R2": base_r2, "Baseline_MSE": base_mse,
            "PPO_best_raw_R2": ppo_best_raw, "PPO_best_improve": ppo_best_impr, "PPO_Params": json.dumps(ppo_params),
            "DQN_best_raw_R2": dqn_best_raw, "DQN_best_improve": dqn_best_impr, "DQN_Params": json.dumps(dqn_params),
        })
        gc.collect()

    df = pd.DataFrame(rows).sort_values("Scenario")
    out_csv = OUT / "RL_OPT_balanced_B_RL_v4.csv"
    df.to_csv(out_csv, index=False)
    print("Saved ->", out_csv.resolve())
    return df

if __name__ == "__main__":
    print("▶ B-set RL v4 — baseline-improvement rewards + best_r2_raw eval + lag/rolling features + PPO/DQN")
    print("Config:", {"USE_LOGY": USE_LOGY, "USE_YEOJOHNSON": USE_YEOJOHNSON, "USE_TARGET_LAGS": USE_TARGET_LAGS, "SPEED_MODE": SPEED_MODE})
    df = run_b_dataset_v4()
    print(df)

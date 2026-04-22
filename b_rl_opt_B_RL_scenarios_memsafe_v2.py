
import os, gc, warnings, json
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Tuple, Dict

from sklearn.model_selection import TimeSeriesSplit, train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ===========================
# Config
# ===========================
SEED = 42
OUT = Path("b_rl_opt_out"); OUT.mkdir(exist_ok=True, parents=True)
USE_LOGY = True
N_SPLITS = 4            # memory friendly
TOPN_CAND = [10, 15, 20]
TOPN_DEFAULT = 15
NOISE_STD = 0.03
SPEED_MODE = False

# RL/Optuna budgets (lightweight)
PPO_TRIALS = 8 if not SPEED_MODE else 6
DQN_TRIALS = 8 if not SPEED_MODE else 6
RL_ROLLOUT_STEPS = 9000 if not SPEED_MODE else 7000
REPEATS = 2 if SPEED_MODE else 3

# ===========================
# Data (Appliances Energy Prediction, URL)
# ===========================
def load_b() -> Tuple[pd.DataFrame, pd.Series]:
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00374/energydata_complete.csv"
    df = pd.read_csv(url)
    # time features
    df["date"] = pd.to_datetime(df["date"])
    df["hour"] = df["date"].dt.hour
    df["dayofweek"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)

    y = df["Appliances"].astype(np.float32).values
    if USE_LOGY:
        y = np.log1p(y).astype(np.float32)
    X = df.drop(columns=["date","Appliances"]).astype(np.float32)
    return X.reset_index(drop=True), pd.Series(y).reset_index(drop=True)

X_base, y = load_b()
FEATURES = X_base.columns.tolist()
np.random.seed(SEED)

# ===========================
# XGBoost with graceful early-stopping
# ===========================
def make_xgb(n_estimators=350, max_depth=6, lr=0.06):
    from xgboost import XGBRegressor
    return XGBRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=lr,
        subsample=0.85, colsample_bytree=0.85,
        reg_alpha=0.0, reg_lambda=1.0,
        max_bin=256,
        tree_method="gpu_hist",
        predictor="gpu_predictor",
        random_state=SEED,
        n_jobs=1
    )

def fit_predict_xgb(model, Xtr, ytr, Xte, yte):
    try:
        model.fit(Xtr, ytr, eval_set=[(Xte, yte)], verbose=False, early_stopping_rounds=40)
    except TypeError:
        # Older xgboost: no early_stopping in fit
        model.fit(Xtr, ytr, eval_set=[(Xte, yte)], verbose=False)
    return model.predict(Xte)

def chrono_split(X, y, test_ratio=0.3):
    n=len(X); cut=int(n*(1-test_ratio))
    return X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]

def timeseries_cv(X: pd.DataFrame, y: pd.Series, n_splits=N_SPLITS):
    tscv=TimeSeriesSplit(n_splits=n_splits)
    r2s, mses = [], []
    for tr, te in tscv.split(X):
        Xtr, Xte = X.iloc[tr].values, X.iloc[te].values
        ytr, yte = y.iloc[tr].values, y.iloc[te].values
        model = make_xgb()
        pred = fit_predict_xgb(model, Xtr, ytr, Xte, yte)
        r2s.append(r2_score(yte, pred))
        mses.append(mean_squared_error(yte, pred))
        del Xtr, Xte, ytr, yte, pred, model; gc.collect()
    return float(np.mean(r2s)), float(np.std(r2s)), float(np.mean(mses)), r2s

# ===========================
# Scenarios (1..4)
# ===========================
def select_topn(X, y, n=TOPN_DEFAULT):
    Xtr, Xte, ytr, yte = chrono_split(X, y, test_ratio=0.3)
    rf = RandomForestRegressor(n_estimators=400, random_state=SEED, n_jobs=1)
    rf.fit(Xtr, ytr)
    imps = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    return list(imps.head(n).index)

def best_topn_by_fast_eval(X,y):
    best=None
    for n in TOPN_CAND:
        feats = select_topn(X,y,n)
        r2,_,_,_ = timeseries_cv(X[feats], y, n_splits=3 if SPEED_MODE else 4)
        if (best is None) or (r2>best[2]) or (r2==best[2] and n<best[0]):
            best = (n,feats,r2)
    return best

def apply_scn(X: pd.DataFrame, scn:int, best_feats:List[str]=None, noise=NOISE_STD):
    X2 = X.copy()
    if scn in (2,4):
        rng = np.random.default_rng(SEED)
        X2 = X2*(1.0 + rng.normal(0.0, noise, X2.shape)).astype(np.float32)
    if scn in (3,4) and best_feats is not None:
        X2 = X2[best_feats].copy()
    return X2

# ===========================
# RL envs (SB3, CUDA)
# ===========================
try:
    import gymnasium as gym
except Exception:
    import gym as gym

class HparamEnv(gym.Env):
    # PPO: tune XGB (depth, lr, n_estimators) against chrono holdout
    metadata={"render_modes":["human"]}
    def __init__(self, X, y, max_steps=10):
        super().__init__()
        self.X=X; self.y=y; self.max_steps=max_steps
        self.action_space = gym.spaces.Box(
            low=np.array([3, 0.02, 200], dtype=np.float32),
            high=np.array([8, 0.2, 800], dtype=np.float32),
            dtype=np.float32
        )
        self.observation_space = gym.spaces.Box(0.0,1.0,shape=(2,),dtype=np.float32)
        self.steps=0; self.ema=0.0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed); self.steps=0; self.ema=0.0
        return np.array([0.0,1.0],dtype=np.float32), {}

    def step(self, a):
        d=int(np.clip(a[0],3,8)); lr=float(np.clip(a[1],0.02,0.2)); n=int(np.clip(a[2],200,800))
        Xtr,Xte,ytr,yte = chrono_split(self.X, self.y, test_ratio=0.3)
        model = make_xgb(n_estimators=n, max_depth=d, lr=lr)
        pred = fit_predict_xgb(model, Xtr.values, ytr.values, Xte.values, yte.values)
        r2 = r2_score(yte.values, pred)
        self.ema = 0.6*self.ema + 0.4*r2
        reward = self.ema - 0.0004*(d**2)  # tiny complexity penalty
        self.steps += 1
        done = self.steps>=self.max_steps
        obs=np.array([max(self.ema,0.0), 1.0-self.steps/self.max_steps],dtype=np.float32)
        return obs, float(reward), done, False, {"r2":float(self.ema),"depth":d,"lr":lr,"n":n}

class FeatureSelectEnv(gym.Env):
    # DQN: toggle features to maximize R2 with holdout; penalize many features
    metadata={"render_modes":["human"]}
    def __init__(self,X,y,max_steps=24,lam_feat=0.05):
        super().__init__()
        self.X=X.reset_index(drop=True); self.y=y.reset_index(drop=True)
        self.n=self.X.shape[1]; self.max_steps=max_steps; self.lam_feat=lam_feat
        self.observation_space = gym.spaces.Box(0.0,1.0,shape=(self.n+2,),dtype=np.float32)
        self.action_space = gym.spaces.Discrete(self.n+1)
        self.reset()

    def reset(self,seed=None,options=None):
        super().reset(seed=seed)
        self.mask=np.zeros(self.n,dtype=int); self.steps=0; self.ema=-1.0
        return self._obs(),{}

    def _obs(self):
        return np.concatenate([self.mask.astype(np.float32), np.array([self.ema, 1.0-self.steps/self.max_steps],dtype=np.float32)])

    def step(self,act:int):
        term=False; info={}
        if act==self.n:
            term=True
        else:
            self.mask[act]=1-self.mask[act]
        cols=[c for i,c in enumerate(self.X.columns) if self.mask[i]==1]
        if not cols:
            r2=-1.0
        else:
            Xtr,Xte,ytr,yte=chrono_split(self.X[cols], self.y, test_ratio=0.3)
            model=make_xgb()
            pred=fit_predict_xgb(model, Xtr.values, ytr.values, Xte.values, yte.values)
            r2=r2_score(yte.values, pred)
        prev=self.ema; self.ema=0.6*self.ema+0.4*r2 if prev>-0.5 else r2
        self.steps+=1
        if self.steps>=self.max_steps: term=True
        reward=(self.ema-(prev if prev>-0.5 else -1.0)) - self.lam_feat*self.mask.mean()
        info["r2"]=float(self.ema); info["mask"]=self.mask.copy()
        return self._obs(), float(reward), term, False, info

# ===========================
# SB3 + Optuna wrappers
# ===========================
from stable_baselines3 import PPO, DQN
from stable_baselines3.common.vec_env import DummyVecEnv
import optuna

def tune_ppo(X,y,trial):
    n_steps=trial.suggest_categorical("n_steps",[256,512,1024] if not SPEED_MODE else [256,512])
    lr = trial.suggest_float("lr",1e-4,3e-3,log=True)
    gamma=trial.suggest_float("gamma",0.95,0.999)
    batch=trial.suggest_categorical("batch",[128,256,512] if not SPEED_MODE else [128,256])
    env=DummyVecEnv([lambda: HparamEnv(X,y,max_steps=10)])
    model=PPO("MlpPolicy", env, device="cuda", learning_rate=lr, gamma=gamma,
              n_steps=n_steps, batch_size=batch, seed=SEED, verbose=0)
    model.learn(total_timesteps=RL_ROLLOUT_STEPS)
    # evaluate by rolling the policy a few times
    best=-1e9; eval_env=HparamEnv(X,y,max_steps=10)
    for _ in range(4 if SPEED_MODE else 5):
        obs,_=eval_env.reset(); done=False
        while not done:
            a,_=model.predict(obs, deterministic=False)
            obs,rew,done,tr,info=eval_env.step(a)
        best=max(best, float(info["r2"]))
    return best

def tune_dqn(X,y,trial):
    lr = trial.suggest_float("lr",5e-5,3e-3,log=True)
    gamma=trial.suggest_float("gamma",0.90,0.999)
    buffer=trial.suggest_categorical("buffer",[10000,20000])
    target=trial.suggest_categorical("target_update",[200,400,800])
    max_steps=trial.suggest_categorical("max_steps",[18,22,26] if not SPEED_MODE else [18,22])
    env=DummyVecEnv([lambda: FeatureSelectEnv(X,y,max_steps=max_steps,lam_feat=0.05)])
    model=DQN("MlpPolicy", env, device="cuda", learning_rate=lr, gamma=gamma,
              buffer_size=buffer, target_update_interval=target, seed=SEED, verbose=0)
    model.learn(total_timesteps=RL_ROLLOUT_STEPS+1000)
    # greedy rollout to get final mask R2
    single=FeatureSelectEnv(X,y,max_steps=max_steps,lam_feat=0.05)
    obs,_=single.reset(); done=False; best=-1e9
    while not done:
        a,_=model.predict(obs, deterministic=True)
        obs,rew,done,tr,info=single.step(int(a))
        best=max(best, float(info["r2"]))
    return best

# ===========================
# Scenario orchestration
# ===========================
def timeseries_cv_plot(r2_folds, title, path):
    plt.figure(); plt.plot(range(1,len(r2_folds)+1), r2_folds, marker="o")
    plt.title(title); plt.xlabel("Fold"); plt.ylabel("R2"); plt.grid(True, ls="--", lw=0.5); plt.tight_layout(); plt.savefig(path); plt.close()

def bar_compare(d:Dict[str,float], title, path):
    names=list(d.keys()); vals=[d[k] for k in names]
    plt.figure(); plt.bar(names, vals); plt.title(title); plt.ylabel("R2"); plt.tight_layout(); plt.savefig(path); plt.close()

def run_all():
    # TopN selection based on base data (no-leak)
    bestN, best_feats, _ = best_topn_by_fast_eval(X_base, y)

    rows=[]
    # shared studies to reuse information/pruning
    ppo_study = optuna.create_study(direction="maximize", pruner=optuna.pruners.MedianPruner(n_warmup_steps=2))
    dqn_study = optuna.create_study(direction="maximize", pruner=optuna.pruners.MedianPruner(n_warmup_steps=2))

    for scn in (1,2,3,4):
        feats = best_feats if scn in (3,4) else None
        Xs = apply_scn(X_base, scn, best_feats=feats)

        # Baseline (TS CV)
        base_r2, base_sd, base_mse, r2_folds = timeseries_cv(Xs, y, n_splits=N_SPLITS)
        timeseries_cv_plot(r2_folds, f"S{scn} Baseline TS-CV R2", OUT/f"S{scn}_baseline_cv_r2.png")

        # PPO
        ppo_study.optimize(lambda tr: tune_ppo(Xs,y,tr), n_trials=PPO_TRIALS, show_progress_bar=False)
        ppo_best = ppo_study.best_value; ppo_params = ppo_study.best_params

        # DQN
        dqn_study.optimize(lambda tr: tune_dqn(Xs,y,tr), n_trials=DQN_TRIALS, show_progress_bar=False)
        dqn_best = dqn_study.best_value; dqn_params = dqn_study.best_params

        # Repeat stability
        def ppo_once():
            from stable_baselines3.common.vec_env import DummyVecEnv
            env=DummyVecEnv([lambda: HparamEnv(Xs,y,max_steps=10)])
            from stable_baselines3 import PPO as _PPO
            m=_PPO("MlpPolicy", env, device="cuda", seed=SEED, verbose=0,
                   learning_rate=ppo_params.get("lr",1e-3),
                   gamma=ppo_params.get("gamma",0.99),
                   n_steps=ppo_params.get("n_steps",512),
                   batch_size=ppo_params.get("batch",256))
            m.learn(total_timesteps=RL_ROLLOUT_STEPS)
            eval_env=HparamEnv(Xs,y,max_steps=10); best=-1e9
            for _ in range(4):
                obs,_=eval_env.reset(); done=False
                while not done:
                    a,_=m.predict(obs, deterministic=False)
                    obs,rew,done,tr,info=eval_env.step(a)
                best=max(best, float(info["r2"]))
            return best
        ppo_mean = float(np.mean([ppo_once() for _ in range(REPEATS)]))

        def dqn_once():
            from stable_baselines3.common.vec_env import DummyVecEnv as _Dummy
            from stable_baselines3 import DQN as _DQN
            env=_Dummy([lambda: FeatureSelectEnv(Xs,y,max_steps=dqn_params.get("max_steps",22), lam_feat=0.05)])
            m=_DQN("MlpPolicy", env, device="cuda", seed=SEED, verbose=0,
                   learning_rate=dqn_params.get("lr",1e-3),
                   gamma=dqn_params.get("gamma",0.99),
                   buffer_size=dqn_params.get("buffer",10000),
                   target_update_interval=dqn_params.get("target_update",400))
            m.learn(total_timesteps=RL_ROLLOUT_STEPS+500)
            single=FeatureSelectEnv(Xs,y,max_steps=dqn_params.get("max_steps",22), lam_feat=0.05)
            obs,_=single.reset(); done=False; best=-1e9
            while not done:
                a,_=m.predict(obs, deterministic=True)
                obs,rew,done,tr,info=single.step(int(a))
                best=max(best, float(info["r2"]))
            return best
        dqn_mean = float(np.mean([dqn_once() for _ in range(REPEATS)]))

        # Compare bar
        compare = {"Baseline(CV)": base_r2, "PPO(best)": ppo_best, "DQN(best)": dqn_best}
        bar_compare(compare, f"S{scn} Compare", OUT/f"S{scn}_compare_bar.png")

        rows.append({
            "Scenario": scn,
            "TopN_used": len(feats) if feats else Xs.shape[1],
            "Baseline_R2": base_r2, "Baseline_MSE": base_mse,
            "PPO_best_R2": ppo_best, "PPO_mean_R2": ppo_mean, "PPO_Params": json.dumps(ppo_params),
            "DQN_best_R2": dqn_best, "DQN_mean_R2": dqn_mean, "DQN_Params": json.dumps(dqn_params),
        })
        gc.collect()

    df = pd.DataFrame(rows).sort_values("Scenario")
    out_csv = OUT/"RL_OPT_balanced_B_RL_v2.csv"
    df.to_csv(out_csv, index=False)
    print("Saved ->", out_csv.resolve())
    return df

if __name__=="__main__":
    print("▶ RL + Baseline for B-data (Appliances) — 4 scenarios — memsafe v2")
    print("Output folder:", OUT.resolve())
    df = run_all()
    print(df)

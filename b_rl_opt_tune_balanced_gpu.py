
import os
os.environ.setdefault("JOBLIB_TEMP_FOLDER", os.path.abspath("./joblib_tmp"))
os.makedirs(os.environ["JOBLIB_TEMP_FOLDER"], exist_ok=True)

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, List

import optuna
from optuna.exceptions import TrialPruned

from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from xgboost import XGBRegressor  # GPU eval

# ======= CONFIG =======
SEED = 42
CV_FINAL = KFold(n_splits=5, shuffle=True, random_state=SEED)
N_JOBS_FAST = 1
OUT = Path("b_rl_opt_out"); OUT.mkdir(exist_ok=True)
NOISE_STD = 0.05
TOPN_CAND = [8, 12, 20, 30]   # B-data has many features; explore wider TopN
REPEATS = 3
PPO_TRIALS = 8
DQN_TRIALS = 8
BANDIT_ROUNDS = 24

# ======= DATA (B-set: Appliances Energy Prediction) =======
def load_b() -> Tuple[pd.DataFrame, pd.Series]:
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00374/energydata_complete.csv"
    df = pd.read_csv(url)
    # Basic cleaning
    # - Drop 'date' (timestamp) and 'lights' (often weak signal / leakage to be tested separately if needed)
    # - Fill NA if any
    if "date" in df.columns:
        df = df.drop(columns=["date"])
    if "lights" in df.columns:
        df = df.drop(columns=["lights"])
    df = df.dropna().reset_index(drop=True)
    # Target
    y = df["Appliances"].astype(float)
    X = df.drop(columns=["Appliances"]).astype(float)
    return X, y

X_base, y = load_b()
FEATURES = X_base.columns.tolist()

# ======= Evaluation helpers =======
def eval_model_final(X: pd.DataFrame, y: pd.Series):
    model = XGBRegressor(
        n_estimators=500, max_depth=5, learning_rate=0.08,
        tree_method="gpu_hist", predictor="gpu_predictor",
        subsample=0.9, colsample_bytree=0.9,
        random_state=SEED
    )
    scores = cross_validate(
        model, X, y, cv=CV_FINAL,
        scoring={"r2":"r2","mse":"neg_mean_squared_error"},
        n_jobs=-1, return_train_score=False
    )
    r2 = scores["test_r2"].mean()
    r2_std = scores["test_r2"].std()
    mse = -scores["test_mse"].mean()
    return r2, r2_std, mse

def eval_holdout(X: pd.DataFrame, y: pd.Series):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=SEED)
    model = XGBRegressor(
        n_estimators=400, max_depth=5, learning_rate=0.08,
        tree_method="gpu_hist", predictor="gpu_predictor",
        subsample=0.9, colsample_bytree=0.9,
        random_state=SEED
    )
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    r2 = r2_score(yte, pred)
    mse = mean_squared_error(yte, pred)
    return r2, mse

def eval_model_fast(X: pd.DataFrame, y: pd.Series):
    CV3 = KFold(n_splits=3, shuffle=True, random_state=SEED)
    model = XGBRegressor(
        n_estimators=400, max_depth=5, learning_rate=0.08,
        tree_method="gpu_hist", predictor="gpu_predictor",
        subsample=0.9, colsample_bytree=0.9,
        random_state=SEED
    )
    scores = cross_validate(
        model, X, y, cv=CV3,
        scoring={"r2":"r2","mse":"neg_mean_squared_error"},
        n_jobs=N_JOBS_FAST, return_train_score=False
    )
    r2 = scores["test_r2"].mean()
    r2_std = scores["test_r2"].std()
    mse = -scores["test_mse"].mean()
    return r2, r2_std, mse

# ======= scenarios =======
def select_topn(X: pd.DataFrame, y: pd.Series, n: int) -> List[str]:
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=SEED)
    rf = RandomForestRegressor(n_estimators=500, random_state=SEED, n_jobs=N_JOBS_FAST)
    rf.fit(Xtr, ytr)
    imps = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    return list(imps.head(n).index)

def best_topn_by_fast_eval(X: pd.DataFrame, y: pd.Series):
    best=None
    for n in TOPN_CAND:
        feats = select_topn(X, y, n)
        r2, _, _ = eval_model_fast(X[feats], y)
        if (best is None) or (r2 > best[2]) or (r2 == best[2] and n < best[0]):
            best = (n, feats, r2)
    return best

def apply_scn(X: pd.DataFrame, scn: int, best_feats: List[str]=None, noise: float=NOISE_STD) -> pd.DataFrame:
    X2 = X.copy()
    if scn in (2,4):
        rng = np.random.default_rng(SEED)
        X2 = X2 * (1.0 + rng.normal(0.0, noise, X2.shape))
    if scn in (3,4) and best_feats is not None:
        X2 = X2[best_feats].copy()
    return X2

# ======= RL envs =======
try:
    import gymnasium as gym
except Exception:
    import gym as gym

class FeatureSelectEnv(gym.Env):
    metadata = {"render_modes": ["human"]}
    def __init__(self, X: pd.DataFrame, y: pd.Series, max_steps=24, lam_feat=0.06, lam_var=0.02):
        super().__init__()
        self.X = X.reset_index(drop=True)
        self.y = y.reset_index(drop=True)
        self.n = self.X.shape[1]
        self.max_steps = max_steps
        self.lam_feat = lam_feat
        self.lam_var = lam_var

        self.observation_space = gym.spaces.Box(0.0, 1.0, shape=(self.n+2,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(self.n+1)
        self.reset()

    def _score(self, cols: List[str]):
        if len(cols) == 0:
            return -1e9, 1e9
        r2, mse = eval_holdout(self.X[cols], self.y)
        return r2, mse

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.mask = np.zeros(self.n, dtype=int)
        self.steps = 0
        # start with a couple of features to stabilize
        start_cols = [self.X.columns[0]]
        self.curr_r2, self.curr_mse = self._score(start_cols)
        return self._obs(), {}

    def _obs(self):
        return np.concatenate([
            self.mask.astype(np.float32),
            np.array([max(self.curr_r2, -1.0), 1.0 - self.steps/self.max_steps], dtype=np.float32)
        ])

    def step(self, act: int):
        terminated = False
        info = {}
        if act == self.n:
            terminated = True
        else:
            self.mask[act] = 1 - self.mask[act]
        cols = [c for i,c in enumerate(self.X.columns) if self.mask[i]==1]
        prev_r2 = self.curr_r2
        self.curr_r2, self.curr_mse = self._score(cols if cols else [self.X.columns[0]])
        self.steps += 1
        if self.steps >= self.max_steps:
            terminated = True
        feat_ratio = self.mask.mean()
        reward = (self.curr_r2 - prev_r2) - self.lam_feat*feat_ratio - self.lam_var*np.sqrt(max(self.curr_mse, 1e-9))
        info["mask"] = self.mask.copy()
        info["r2"] = self.curr_r2
        return self._obs(), float(reward), terminated, False, info

class HparamEnv(gym.Env):
    metadata = {"render_modes": ["human"]}
    def __init__(self, X: pd.DataFrame, y: pd.Series, max_steps=10):
        super().__init__()
        self.X = X; self.y = y; self.max_steps = max_steps
        self.action_space = gym.spaces.Box(low=np.array([3, 0.01, 200], dtype=np.float32),
                                           high=np.array([8, 0.2, 800], dtype=np.float32),
                                           dtype=np.float32)
        self.observation_space = gym.spaces.Box(0.0, 1.0, shape=(2,), dtype=np.float32)
        self.steps = 0; self.last_r2 = 0.0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0; self.last_r2 = 0.0
        return np.array([0.0, 1.0], dtype=np.float32), {}

    def step(self, a):
        depth = int(np.clip(a[0], 3, 8))
        lr = float(np.clip(a[1], 0.01, 0.2))
        n = int(np.clip(a[2], 200, 800))
        Xtr, Xte, ytr, yte = train_test_split(self.X, self.y, test_size=0.3, random_state=SEED)
        model = XGBRegressor(
            n_estimators=n, max_depth=depth, learning_rate=lr,
            tree_method="gpu_hist", predictor="gpu_predictor",
            subsample=0.9, colsample_bytree=0.9,
            random_state=SEED
        )
        model.fit(Xtr, ytr)
        r2 = r2_score(yte, model.predict(Xte))
        reward = (r2 - self.last_r2)
        self.last_r2 = r2
        self.steps += 1
        done = self.steps >= self.max_steps
        obs = np.array([max(self.last_r2, 0.0), 1.0 - self.steps/self.max_steps], dtype=np.float32)
        return obs, float(reward), done, False, {"depth":depth, "lr":lr, "n":n, "r2":r2}

# ======= SB3 (CUDA) =======
from stable_baselines3 import PPO, DQN
from stable_baselines3.common.vec_env import DummyVecEnv

def tune_ppo(X: pd.DataFrame, y: pd.Series, trial: optuna.trial.Trial) -> float:
    try:
        n_steps = trial.suggest_categorical("n_steps", [256, 512, 1024])
        lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
        gamma = trial.suggest_float("gamma", 0.95, 0.999)
        clip = trial.suggest_float("clip", 0.1, 0.3)
        batch = trial.suggest_categorical("batch_size", [128, 256, 512])

        env = DummyVecEnv([lambda: HparamEnv(X, y, max_steps=10)])
        model = PPO("MlpPolicy", env, device="cuda",
                    learning_rate=lr, gamma=gamma, clip_range=clip,
                    n_steps=n_steps, batch_size=batch, seed=SEED, verbose=0)
        model.learn(total_timesteps=10000)

        eval_env = HparamEnv(X, y, max_steps=10)
        best = -1e9
        for _ in range(5):
            obs,_ = eval_env.reset()
            done = False
            while not done:
                act, _ = model.predict(obs, deterministic=False)
                obs, rew, done, trunc, info = eval_env.step(act)
            best = max(best, float(info["r2"]))
        return best
    except MemoryError:
        raise TrialPruned("MemoryError during PPO tuning")

def tune_dqn(X: pd.DataFrame, y: pd.Series, trial: optuna.trial.Trial, n_feat: int) -> float:
    try:
        lr = trial.suggest_float("lr", 5e-5, 5e-3, log=True)
        gamma = trial.suggest_float("gamma", 0.90, 0.999)
        eps_final = trial.suggest_float("exploration_final_eps", 0.01, 0.2)
        buffer = trial.suggest_categorical("buffer", [10000, 20000])
        target = trial.suggest_categorical("target_update", [200, 400, 800])
        max_steps = trial.suggest_categorical("max_steps", [16, 20, 24])

        env = DummyVecEnv([lambda: FeatureSelectEnv(X, y, max_steps=max_steps, lam_feat=0.06, lam_var=0.02)])
        model = DQN("MlpPolicy", env, device="cuda", learning_rate=lr, gamma=gamma,
                    buffer_size=buffer, exploration_final_eps=eps_final,
                    target_update_interval=target, seed=SEED, verbose=0)
        model.learn(total_timesteps=14000)

        single = FeatureSelectEnv(X, y, max_steps=max_steps, lam_feat=0.06, lam_var=0.02)
        obs,_ = single.reset()
        done = False; best_r2 = -1e9; best_mask=None
        while not done:
            act, _ = model.predict(obs, deterministic=True)
            obs, rew, done, trunc, info = single.step(int(act))
            if info.get("r2", -1e9) > best_r2:
                best_r2 = info["r2"]; best_mask = info["mask"].copy()

        if best_mask is None or best_mask.sum() == 0:
            cols = [X.columns[0]]
        else:
            cols = [c for i,c in enumerate(X.columns) if best_mask[i]==1]
        r2, _ = eval_holdout(X[cols], y)
        return float(r2)
    except MemoryError:
        raise TrialPruned("MemoryError during DQN tuning")

# ======= Bandit =======
ARMS = [
    ("XGB_d5_lr0.08_n500", XGBRegressor(n_estimators=500, max_depth=5, learning_rate=0.08,
                                        tree_method="gpu_hist", predictor="gpu_predictor",
                                        subsample=0.9, colsample_bytree=0.9, random_state=SEED)),
    ("XGB_d6_lr0.06_n600", XGBRegressor(n_estimators=600, max_depth=6, learning_rate=0.06,
                                        tree_method="gpu_hist", predictor="gpu_predictor",
                                        subsample=0.9, colsample_bytree=0.9, random_state=SEED)),
    ("Ridge_a1.0", Ridge(alpha=1.0, random_state=SEED)),
    ("RF_None_n600", RandomForestRegressor(max_depth=None, n_estimators=600, random_state=SEED, n_jobs=N_JOBS_FAST)),
]

class Thompson:
    def __init__(self, k: int): self.a=np.ones(k); self.b=np.ones(k)
    def pick(self) -> int: return int(np.argmax(np.random.beta(self.a, self.b)))
    def update(self, i: int, r2: float):
        r = np.clip((r2 + 0.1)/1.1, 0, 1); self.a[i]+=r; self.b[i]+=(1-r)

def run_bandit(X: pd.DataFrame, y: pd.Series, rounds=BANDIT_ROUNDS):
    ts = Thompson(len(ARMS))
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=SEED)
    best=-1e9; best_arm=None
    for t in range(rounds):
        i = ts.pick(); name, model = ARMS[i]
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        r2 = r2_score(yte, pred)
        ts.update(i, r2)
        if r2 > best:
            best, best_arm = float(r2), name
    return best, best_arm

# ======= Orchestrate =======
def run_b_dataset():
    # TopN for S3/S4
    bestN, best_feats, _ = best_topn_by_fast_eval(X_base, y)

    rows = []
    # Optuna studies with pruners
    ppo_study = optuna.create_study(direction="maximize",
                                    pruner=optuna.pruners.MedianPruner(n_warmup_steps=3))
    dqn_study = optuna.create_study(direction="maximize",
                                    pruner=optuna.pruners.MedianPruner(n_warmup_steps=3))

    for scn in (1,2,3,4):
        feats = best_feats if scn in (3,4) else None
        Xs = apply_scn(X_base, scn, best_feats=feats)

        # Final baseline
        base_r2, base_sd, base_mse = eval_model_final(Xs, y)

        # PPO
        def ppo_objective(trial): return tune_ppo(Xs, y, trial)
        ppo_study.optimize(ppo_objective, n_trials=PPO_TRIALS, show_progress_bar=False)
        ppo_best = ppo_study.best_value
        ppo_params = ppo_study.best_params

        # DQN
        def dqn_objective(trial): return tune_dqn(Xs, y, trial, Xs.shape[1])
        dqn_study.optimize(dqn_objective, n_trials=DQN_TRIALS, show_progress_bar=False)
        dqn_best = dqn_study.best_value
        dqn_params = dqn_study.best_params

        # Bandit
        bandit_best, bandit_arm = run_bandit(Xs, y)

        # Repeats (fast holdout)
        from stable_baselines3.common.vec_env import DummyVecEnv
        env = DummyVecEnv([lambda: HparamEnv(Xs, y, max_steps=10)])
        def ppo_eval_once():
            model=PPO("MlpPolicy", env, device="cuda", seed=SEED, verbose=0,
                      learning_rate=ppo_params["lr"], gamma=ppo_params["gamma"],
                      clip_range=ppo_params["clip"], n_steps=ppo_params["n_steps"],
                      batch_size=ppo_params["batch_size"])
            model.learn(total_timesteps=11000)
            eval_env=HparamEnv(Xs, y, max_steps=10)
            best=-1e9
            for _ in range(5):
                obs,_=eval_env.reset(); done=False
                while not done:
                    a,_=model.predict(obs, deterministic=False)
                    obs,rew,done,tr,info=eval_env.step(a)
                best=max(best, float(info["r2"]))
            return best
        ppo_runs=[ppo_eval_once() for _ in range(REPEATS)]
        ppo_mean=float(np.mean(ppo_runs))

        from stable_baselines3 import DQN as _DQN
        from stable_baselines3.common.vec_env import DummyVecEnv as _Dummy
        def dqn_eval_once():
            env=_Dummy([lambda: FeatureSelectEnv(Xs, y, max_steps=dqn_params["max_steps"], lam_feat=0.06, lam_var=0.02)])
            model=_DQN("MlpPolicy", env, device="cuda", seed=SEED, verbose=0,
                       learning_rate=dqn_params["lr"], gamma=dqn_params["gamma"],
                       buffer_size=dqn_params["buffer"], exploration_final_eps=dqn_params["exploration_final_eps"],
                       target_update_interval=dqn_params["target_update"])
            model.learn(total_timesteps=13000)
            single=FeatureSelectEnv(Xs, y, max_steps=dqn_params["max_steps"], lam_feat=0.06, lam_var=0.02)
            obs,_=single.reset(); done=False; best_r2=-1e9
            while not done:
                a,_=model.predict(obs, deterministic=True)
                obs,rew,done,tr,info=single.step(int(a))
                if info.get("r2",-1e9) > best_r2: best_r2=float(info["r2"])
            return best_r2
        dqn_runs=[dqn_eval_once() for _ in range(REPEATS)]
        dqn_mean=float(np.mean(dqn_runs))

        rows.append({
            "Target": "Appliances",
            "Scenario": scn,
            "TopN_used": len(feats) if feats else Xs.shape[1],
            "Baseline_R2": base_r2, "Baseline_MSE": base_mse,
            "Bandit_R2_holdout": bandit_best, "Bandit_BestArm": bandit_arm,
            "PPO_best_trial_R2_holdout": ppo_best, "PPO_mean_R2_holdout": ppo_mean, "PPO_Params": ppo_params,
            "DQN_best_trial_R2_holdout": dqn_best, "DQN_mean_R2_holdout": dqn_mean, "DQN_Params": dqn_params
        })

    df = pd.DataFrame(rows).sort_values(["Scenario"])
    df.to_csv(OUT / "RL_OPT_balanced_B.csv", index=False)
    return df

if __name__ == "__main__":
    print("▶ Balanced+GPU RL tuning for B-set (Appliances). 4 scenarios.")
    print("Output folder:", OUT.resolve())
    dfB = run_b_dataset()
    print(dfB)
    print("Saved ->", (OUT / "RL_OPT_balanced_B.csv").resolve())

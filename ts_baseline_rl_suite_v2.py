
# ts_baseline_rl_suite_v2.py
# All-in-one experiment:
#  - Baselines (XGB, LSTM, GRU, TCN) on time-series
#  - RL models (4 total):
#      1) PPO_Residual (general): per-step residual adjustment (continuous action)
#      2) DQN_Residual (general): per-step residual adjustment (discrete action)
#      3) PPO_Bias (experiment E1): episode-wide constant bias adjustment
#      4) DQN_Smooth (experiment E2): residual adjustment + smoothness penalty (discrete action)
#  - Scenarios: S1 base, S2 noise, S3 TopN, S4 TopN+noise
# Dataset: UCI Appliances Energy Prediction
# Outputs: ./ts_rl_out_v2/TS_B_RL_suite_results_v2.csv

import os
import gc
import math
import warnings
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import PowerTransformer
from sklearn.ensemble import RandomForestRegressor

warnings.filterwarnings("ignore")

try:
    import xgboost as xgb
    HAS_XGB = True
except Exception:
    HAS_XGB = False

try:
    from stable_baselines3 import PPO, DQN
    from stable_baselines3.common.vec_env import DummyVecEnv
    import gymnasium as gym
except Exception:
    try:
        import gym as gym
        from stable_baselines3 import PPO, DQN
        from stable_baselines3.common.vec_env import DummyVecEnv
    except Exception:
        gym = None

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

OUT = Path("ts_rl_out_v2"); OUT.mkdir(exist_ok=True, parents=True)

WINDOW = 24
HORIZON = 1
BATCH = 256
EPOCHS = 12
LR = 1e-3
HIDDEN = 128

USE_LOGY = False
USE_YEOJOHNSON = True
NOISE_STD = 0.03
TOPN_CAND = [10, 15, 20]

SPEED_MODE = True
PPO_STEPS = 9000 if SPEED_MODE else 18000
DQN_STEPS = 10000 if SPEED_MODE else 20000

def chrono_split_idx(n, test_ratio=0.3):
    cut = int(n*(1-test_ratio))
    return np.arange(0,cut), np.arange(cut,n)

def load_b():
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00374/energydata_complete.csv"
    df = pd.read_csv(url)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    df["hour"] = df["date"].dt.hour
    df["dayofweek"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["is_weekend"] = (df["dayofweek"]>=5).astype(int)

    for col in ["T1","RH_1","T_out","RH_out","lights"]:
        if col in df.columns:
            df[f"{col}_roll3"] = df[col].rolling(3, min_periods=1).mean()
            df[f"{col}_roll6"] = df[col].rolling(6, min_periods=1).mean()

    y = df["Appliances"].astype(np.float32).values
    if USE_LOGY and not USE_YEOJOHNSON:
        y = np.log1p(y).astype(np.float32)
    elif USE_YEOJOHNSON:
        pt = PowerTransformer(method="yeo-johnson", standardize=False)
        y = pt.fit_transform(y.reshape(-1,1)).ravel().astype(np.float32)

    X = df.drop(columns=["date","Appliances"]).astype(np.float32)
    Xy = pd.concat([X, pd.Series(y, name="y")], axis=1).dropna().reset_index(drop=True)
    return Xy.drop(columns=["y"]), Xy["y"].astype(np.float32)

def make_sequences(X_df, y_ser, window=WINDOW, horizon=HORIZON):
    X = X_df.values; y = y_ser.values
    n, m = X.shape
    seqs=[]; tgts=[]
    for t in range(window, n-horizon+1):
        seqs.append(X[t-window:t,:])
        tgts.append(y[t+horizon-1])
    return np.asarray(seqs, dtype=np.float32), np.asarray(tgts, dtype=np.float32)

class SeqDataset(Dataset):
    def __init__(self, X_seq, y_seq):
        self.X=X_seq; self.y=y_seq
    def __len__(self): return len(self.X)
    def __getitem__(self,i):
        return torch.from_numpy(self.X[i]), torch.from_numpy(np.array(self.y[i], dtype=np.float32))

class LSTMReg(nn.Module):
    def __init__(self, n_feat, hidden=HIDDEN):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, batch_first=True)
        self.fc = nn.Linear(hidden,1)
    def forward(self, x):
        out,_ = self.lstm(x)
        h = out[:,-1,:]
        return self.fc(h).squeeze(-1)

class GRUReg(nn.Module):
    def __init__(self, n_feat, hidden=HIDDEN):
        super().__init__()
        self.gru = nn.GRU(n_feat, hidden, batch_first=True)
        self.fc = nn.Linear(hidden,1)
    def forward(self, x):
        out,_ = self.gru(x)
        h = out[:,-1,:]
        return self.fc(h).squeeze(-1)

class SimpleTCN(nn.Module):
    def __init__(self, n_feat, hidden=HIDDEN, levels=3, k=3):
        super().__init__()
        layers=[]; ch=n_feat
        for _ in range(levels):
            layers += [nn.Conv1d(ch, hidden, kernel_size=k, padding=k-1), nn.ReLU()]
            ch=hidden
        self.net = nn.Sequential(*layers)
        self.fc = nn.Linear(hidden,1)
    def forward(self, x):
        x = x.transpose(1,2)
        h = self.net(x)
        h_last = h[:,:,-1]
        return self.fc(h_last).squeeze(-1)

def train_torch_model(model, train_loader, val_loader, epochs=EPOCHS, lr=LR):
    model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    best=np.inf; best_state=None
    for ep in range(epochs):
        model.train()
        for xb,yb in train_loader:
            xb=xb.to(DEVICE); yb=yb.to(DEVICE)
            pred=model(xb); loss=loss_fn(pred,yb)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval(); val_loss=0.0; n=0
        with torch.no_grad():
            for xb,yb in val_loader:
                xb=xb.to(DEVICE); yb=yb.to(DEVICE)
                p=model(xb); val_loss += (p-yb).pow(2).sum().item(); n+=len(yb)
        mse = val_loss/max(n,1)
        if mse<best: best=mse; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    if best_state is not None: model.load_state_dict(best_state)
    return model

def predict_torch_model(model, loader):
    model.eval(); out=[]
    with torch.no_grad():
        for xb,yb in loader:
            xb=xb.to(DEVICE)
            p=model(xb).detach().cpu().numpy()
            out.append(p)
    return np.concatenate(out, axis=0)

def xgb_cv(X,y,n_splits=4):
    if not HAS_XGB: return np.nan, np.nan, np.nan, []
    tscv = TimeSeriesSplit(n_splits=n_splits)
    r2s=[]; mses=[]; preds=[]
    for tr,te in tscv.split(X):
        Xtr,Xte = X.iloc[tr].values, X.iloc[te].values
        ytr,yte = y.iloc[tr].values, y.iloc[te].values
        model = xgb.XGBRegressor(
            n_estimators=700, max_depth=7, learning_rate=0.06,
            subsample=0.9, colsample_bytree=0.9,
            tree_method="gpu_hist" if torch.cuda.is_available() else "hist",
            predictor="gpu_predictor" if torch.cuda.is_available() else "auto",
            random_state=SEED, n_jobs=4
        )
        model.fit(Xtr,ytr, eval_set=[(Xte,yte)], verbose=False)
        p = model.predict(Xte)
        r2s.append(r2_score(yte,p)); mses.append(mean_squared_error(yte,p)); preds.append(p)
    return float(np.mean(r2s)), float(np.std(r2s)), float(np.mean(mses)), r2s

def select_topn(X,y,n=15):
    idx_tr, idx_te = chrono_split_idx(len(X), 0.3)
    rf = RandomForestRegressor(n_estimators=500, random_state=SEED, n_jobs=4)
    rf.fit(X.iloc[idx_tr], y.iloc[idx_tr])
    imps = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    return list(imps.head(n).index)

def apply_scenario(X,y,scn,topn_feats=None, noise_std=0.03):
    X2 = X.copy()
    if scn in (2,4):
        rng=np.random.default_rng(SEED)
        X2 = X2 * (1.0 + rng.normal(0.0, noise_std, X2.shape)).astype(np.float32)
    if scn in (3,4) and topn_feats is not None:
        X2 = X2[topn_feats].copy()
    return X2, y.copy()

def dl_cv(model_name, X, y, n_splits=4, window=WINDOW):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    r2s=[]; mses=[]
    for tr,te in tscv.split(X):
        Xtr_df, Xte_df = X.iloc[tr], X.iloc[te]
        ytr, yte = y.iloc[tr], y.iloc[te]
        Xtr_seq, ytr_seq = make_sequences(Xtr_df, ytr, window, HORIZON)
        Xte_seq, yte_seq = make_sequences(Xte_df, yte, window, HORIZON)
        if len(Xtr_seq)==0 or len(Xte_seq)==0: continue
        dl_tr = DataLoader(SeqDataset(Xtr_seq,ytr_seq), batch_size=BATCH, shuffle=True)
        dl_te = DataLoader(SeqDataset(Xte_seq,yte_seq), batch_size=BATCH, shuffle=False)
        n_feat = X.shape[1]
        if model_name=="lstm": model=LSTMReg(n_feat)
        elif model_name=="gru": model=GRUReg(n_feat)
        else: model=SimpleTCN(n_feat)
        model = train_torch_model(model, dl_tr, dl_te, epochs=EPOCHS, lr=LR)
        pred = predict_torch_model(model, dl_te)
        r2s.append(r2_score(yte_seq, pred)); mses.append(mean_squared_error(yte_seq, pred))
        del model, dl_tr, dl_te, Xtr_seq, ytr_seq, Xte_seq, yte_seq, pred; gc.collect()
    if len(r2s)==0: return np.nan, np.nan, np.nan
    return float(np.mean(r2s)), float(np.std(r2s)), float(np.mean(mses))

# ===== RL Envs (4 models) =====
if gym is not None:
    class _BaseFrozen(nn.Module):
        def __init__(self, n_feat, kind="gru"):
            super().__init__()
            self.kind = kind
            if kind=="gru": self.model = GRUReg(n_feat)
            else: self.model = LSTMReg(n_feat)
        def forward(self, x): return self.model(x)

    def _fit_frozen_predictor(X_df, y_ser, window=WINDOW, kind="gru"):
        idx_tr, idx_te = chrono_split_idx(len(X_df), 0.3)
        Xtr, ytr = X_df.iloc[idx_tr], y_ser.iloc[idx_tr]
        Xte, yte = X_df.iloc[idx_te], y_ser.iloc[idx_te]
        Xtr_seq, ytr_seq = make_sequences(Xtr, ytr, window, HORIZON)
        Xte_seq, yte_seq = make_sequences(Xte, yte, window, HORIZON)
        n_feat = X_df.shape[1]
        base = _BaseFrozen(n_feat, kind=kind).to(DEVICE)
        tr_loader = DataLoader(SeqDataset(Xtr_seq,ytr_seq), batch_size=BATCH, shuffle=True)
        te_loader = DataLoader(SeqDataset(Xte_seq,yte_seq), batch_size=BATCH, shuffle=False)
        base = train_torch_model(base, tr_loader, te_loader, epochs=max(8, EPOCHS//2))
        return base, torch.from_numpy(Xte_seq).to(DEVICE), torch.from_numpy(yte_seq).to(DEVICE)

    class PPOResidualEnv(gym.Env):
        metadata={"render_modes":["human"]}
        def __init__(self, X_df, y_ser, window=WINDOW):
            super().__init__()
            self.base, self.X_seq, self.y_seq = _fit_frozen_predictor(X_df, y_ser, window, kind="gru")
            self.T = len(self.y_seq); self.t=0; self.prev=0.0
            self.action_space = gym.spaces.Box(low=np.array([-10.0],dtype=np.float32),
                                               high=np.array([10.0],dtype=np.float32), dtype=np.float32)
            self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(2,), dtype=np.float32)
        def reset(self, seed=None, options=None):
            super().reset(seed=seed); self.t=0; self.prev=0.0
            with torch.no_grad(): p=self.base(self.X_seq[self.t:self.t+1]).item()
            return np.array([p, self.prev], dtype=np.float32), {}
        def step(self, action):
            adj=float(np.clip(action[0], -10.0, 10.0))
            with torch.no_grad(): p=self.base(self.X_seq[self.t:self.t+1]).item()
            y=float(self.y_seq[self.t].item()); pred=p+adj; err=pred-y
            reward = - (err**2)
            self.prev = pred; self.t+=1; done = self.t>=self.T
            obs = np.array([p, self.prev], dtype=np.float32)
            info={"y":y,"pred":pred,"base_pred":p,"adj":adj,"err":err}
            return obs, float(reward), done, False, info

    class DQNResidualDiscrete(gym.Env):
        metadata={"render_modes":["human"]}
        def __init__(self, X_df, y_ser, window=WINDOW):
            super().__init__()
            self.env = PPOResidualEnv(X_df, y_ser, window)
            self.actions = np.linspace(-10,10,21).astype(np.float32)
            self.action_space = gym.spaces.Discrete(len(self.actions))
            self.observation_space = self.env.observation_space
        def reset(self, seed=None, options=None):
            return self.env.reset(seed=seed, options=options)
        def step(self, a):
            act = np.array([self.actions[int(a)]], dtype=np.float32)
            return self.env.step(act)

    class PPOBiasEnv(gym.Env):
        metadata={"render_modes":["human"]}
        def __init__(self, X_df, y_ser, window=WINDOW):
            super().__init__()
            self.base, self.X_seq, self.y_seq = _fit_frozen_predictor(X_df, y_ser, window, kind="gru")
            self.T=len(self.y_seq); self.t=0; self.bias=0.0
            self.action_space = gym.spaces.Box(low=np.array([-5.0],dtype=np.float32),
                                               high=np.array([5.0],dtype=np.float32), dtype=np.float32)
            self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(2,), dtype=np.float32)
        def reset(self, seed=None, options=None):
            super().reset(seed=seed); self.t=0; self.bias=0.0
            with torch.no_grad(): p=self.base(self.X_seq[self.t:self.t+1]).item()
            return np.array([p,self.bias], dtype=np.float32), {}
        def step(self, action):
            delta=float(np.clip(action[0], -5.0, 5.0)); self.bias += delta
            with torch.no_grad(): p=self.base(self.X_seq[self.t:self.t+1]).item()
            y=float(self.y_seq[self.t].item()); pred=p+self.bias; err=pred-y
            rew = - (err**2)
            self.t+=1; done=self.t>=self.T
            obs=np.array([p,self.bias], dtype=np.float32)
            info={"y":y,"pred":pred,"base_pred":p,"bias":self.bias,"err":err}
            return obs, float(rew), done, False, info

    class DQNSmoothDiscrete(gym.Env):
        metadata={"render_modes":["human"]}
        def __init__(self, X_df, y_ser, window=WINDOW, lam_smooth=0.05):
            super().__init__()
            self.base, self.X_seq, self.y_seq = _fit_frozen_predictor(X_df, y_ser, window, kind="lstm")
            self.T=len(self.y_seq); self.t=0; self.prev_pred=0.0; self.lam=lam_smooth
            self.actions = np.linspace(-10,10,21).astype(np.float32)
            self.action_space = gym.spaces.Discrete(len(self.actions))
            self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(2,), dtype=np.float32)
        def reset(self, seed=None, options=None):
            super().reset(seed=seed); self.t=0; self.prev_pred=0.0
            with torch.no_grad(): p=self.base(self.X_seq[self.t:self.t+1]).item()
            return np.array([p,self.prev_pred], dtype=np.float32), {}
        def step(self, a):
            adj=float(self.actions[int(a)])
            with torch.no_grad(): p=self.base(self.X_seq[self.t:self.t+1]).item()
            y=float(self.y_seq[self.t].item()); pred=p+adj; err=pred-y
            smooth = (pred - self.prev_pred)**2
            rew = - (err**2) - self.lam * smooth
            self.prev_pred = pred
            self.t+=1; done=self.t>=self.T
            obs=np.array([p,self.prev_pred], dtype=np.float32)
            info={"y":y,"pred":pred,"base_pred":p,"adj":adj,"err":err}
            return obs, float(rew), done, False, info

def run_scenarios():
    X_base, y = load_b()
    topn = select_topn(X_base, y, n=TOPN_CAND[1])
    rows=[]
    for scn in [1,2,3,4]:
        Xs, ys = apply_scenario(X_base, y, scn, topn_feats=topn)

        xgb_r2, _, xgb_mse, _ = xgb_cv(Xs, ys, n_splits=4) if HAS_XGB else (np.nan,np.nan,np.nan,[])
        lstm_r2, _, lstm_mse = dl_cv("lstm", Xs, ys, n_splits=4, window=WINDOW)
        gru_r2,  _, gru_mse  = dl_cv("gru",  Xs, ys, n_splits=4, window=WINDOW)
        tcn_r2,  _, tcn_mse  = dl_cv("tcn",  Xs, ys, n_splits=4, window=WINDOW)

        PPO_res_R2 = np.nan; DQN_res_R2 = np.nan; PPO_bias_R2 = np.nan; DQN_smooth_R2 = np.nan
        if gym is not None:
            def mk_ppo_res(): return PPOResidualEnv(Xs, ys, window=WINDOW)
            env = DummyVecEnv([mk_ppo_res])
            ppo = PPO("MlpPolicy", env, device=DEVICE, verbose=0, learning_rate=3e-4, n_steps=512, batch_size=256, gamma=0.99)
            ppo.learn(total_timesteps=PPO_STEPS)
            e = mk_ppo_res(); obs,_=e.reset(); done=False; preds=[]; trues=[]
            while not done:
                a,_ = ppo.predict(obs, deterministic=True)
                obs, rew, done, trunc, info = e.step(a)
                preds.append(info["pred"]); trues.append(info["y"])
            PPO_res_R2 = r2_score(trues, preds)

            def mk_dqn_res(): return DQNResidualDiscrete(Xs, ys, window=WINDOW)
            env2 = DummyVecEnv([mk_dqn_res])
            dqn = DQN("MlpPolicy", env2, device=DEVICE, verbose=0, learning_rate=5e-4, buffer_size=30000,
                      exploration_final_eps=0.1, target_update_interval=600, gamma=0.98)
            dqn.learn(total_timesteps=DQN_STEPS)
            e2 = mk_dqn_res(); obs,_=e2.reset(); done=False; preds=[]; trues=[]
            while not done:
                a,_ = dqn.predict(obs, deterministic=True)
                obs, rew, done, trunc, info = e2.step(int(a))
                preds.append(info["pred"]); trues.append(info["y"])
            DQN_res_R2 = r2_score(trues, preds)

            def mk_ppo_bias(): return PPOBiasEnv(Xs, ys, window=WINDOW)
            env3 = DummyVecEnv([mk_ppo_bias])
            ppo_b = PPO("MlpPolicy", env3, device=DEVICE, verbose=0, learning_rate=3e-4, n_steps=512, batch_size=256, gamma=0.99)
            ppo_b.learn(total_timesteps=PPO_STEPS)
            e3 = mk_ppo_bias(); obs,_=e3.reset(); done=False; preds=[]; trues=[]
            while not done:
                a,_ = ppo_b.predict(obs, deterministic=True)
                obs, rew, done, trunc, info = e3.step(a)
                preds.append(info["pred"]); trues.append(info["y"])
            PPO_bias_R2 = r2_score(trues, preds)

            def mk_dqn_smooth(): return DQNSmoothDiscrete(Xs, ys, window=WINDOW, lam_smooth=0.05)
            env4 = DummyVecEnv([mk_dqn_smooth])
            dqn_s = DQN("MlpPolicy", env4, device=DEVICE, verbose=0, learning_rate=5e-4, buffer_size=30000,
                        exploration_final_eps=0.1, target_update_interval=600, gamma=0.98)
            dqn_s.learn(total_timesteps=DQN_STEPS)
            e4 = mk_dqn_smooth(); obs,_=e4.reset(); done=False; preds=[]; trues=[]
            while not done:
                a,_ = dqn_s.predict(obs, deterministic=True)
                obs, rew, done, trunc, info = e4.step(int(a))
                preds.append(info["pred"]); trues.append(info["y"])
            DQN_smooth_R2 = r2_score(trues, preds)

        rows.append({
            "Scenario": scn,
            "Features": Xs.shape[1],
            "XGB_R2": xgb_r2, "XGB_MSE": xgb_mse,
            "LSTM_R2": lstm_r2, "LSTM_MSE": lstm_mse,
            "GRU_R2": gru_r2, "GRU_MSE": gru_mse,
            "TCN_R2": tcn_r2, "TCN_MSE": tcn_mse,
            "PPO_Residual_R2": PPO_res_R2,
            "DQN_Residual_R2": DQN_res_R2,
            "PPO_Bias_R2": PPO_bias_R2,
            "DQN_Smooth_R2": DQN_smooth_R2
        })
        pd.DataFrame(rows).to_csv(OUT / "results_running_v2.csv", index=False)
        gc.collect()

    df = pd.DataFrame(rows)
    out_csv = OUT / "TS_B_RL_suite_results_v2.csv"
    df.to_csv(out_csv, index=False)
    print("Saved ->", out_csv.resolve())
    print(df)
    return df

if __name__ == "__main__":
    print("Device:", DEVICE)
    run_scenarios()

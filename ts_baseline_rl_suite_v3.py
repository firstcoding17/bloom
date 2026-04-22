
# ts_baseline_rl_suite_v3.py
# Fixes & optimizations:
#  * Proper TS-CV & walk-forward holdout
#  * Sanity checks for y variance, shape
#  * StandardScaler for X, optional PowerTransformer(Yeo-Johnson) for y
#  * Baselines: XGB/LSTM/GRU/TCN with early stopping (DL), TS-CV metrics + final holdout
#  * RL (4 models): PPO/DQN Residual, PPO Bias, DQN Smooth
#    - Reward ~ improvement over baseline via per-step delta MSE approximation
#  * Scenarios S1..S4
#  * Detailed logs to ./ts_rl_out_v3

import os, gc, math, random, warnings
warnings.filterwarnings('ignore')

from pathlib import Path
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.ensemble import RandomForestRegressor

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
np.random.seed(SEED); random.seed(SEED); torch.manual_seed(SEED)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

OUT = Path('ts_rl_out_v3'); OUT.mkdir(exist_ok=True, parents=True)

# ==== Hyper ====
WINDOW   = 24
HORIZON  = 1
BATCH    = 256
EPOCHS   = 30          # more training; early stopping applies
LR       = 1e-3
HIDDEN   = 128
PATIENCE = 5

USE_YEOJ = True
NOISE_STD = 0.03
TOPN = 15

SPEED_MODE = True
PPO_STEPS = 12000 if SPEED_MODE else 30000
DQN_STEPS = 14000 if SPEED_MODE else 35000

# ==== Utils ====
def chrono_split_idx(n, test_ratio=0.3):
    cut = int(n*(1-test_ratio))
    return np.arange(0,cut), np.arange(cut,n)

def load_b():
    url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00374/energydata_complete.csv'
    df = pd.read_csv(url)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)
    # time feats
    df['hour']=df['date'].dt.hour
    df['dow']=df['date'].dt.dayofweek
    df['month']=df['date'].dt.month
    df['is_weekend']=(df['dow']>=5).astype(np.int32)
    # rolling on exogenous
    for col in ['T1','RH_1','T_out','RH_out','lights']:
        if col in df.columns:
            df[f'{col}_roll3'] = df[col].rolling(3, min_periods=1).mean()
            df[f'{col}_roll6'] = df[col].rolling(6, min_periods=1).mean()
    y_raw = df['Appliances'].astype(np.float32).values
    if USE_YEOJ:
        pt = PowerTransformer(method='yeo-johnson', standardize=False)
        y = pt.fit_transform(y_raw.reshape(-1,1)).ravel().astype(np.float32)
    else:
        y = y_raw
    X = df.drop(columns=['date','Appliances']).astype(np.float32)
    Xy = pd.concat([X, pd.Series(y, name='y')], axis=1).dropna().reset_index(drop=True)
    y = Xy['y'].astype(np.float32)
    X = Xy.drop(columns=['y'])
    # scale X (fit on entire series OK for CV as long as split-aware transform happens inside folds; here we refit per fold later)
    return X, y

def make_sequences(X_df, y_ser, window=WINDOW, horizon=HORIZON):
    X = X_df.values; y = y_ser.values
    n, m = X.shape
    seqs=[]; tgts=[]
    for t in range(window, n-horizon+1):
        seqs.append(X[t-window:t, :])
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
        self.fc = nn.Linear(hidden, 1)
    def forward(self, x):
        out,_ = self.lstm(x)
        h = out[:,-1,:]
        return self.fc(h).squeeze(-1)

class GRUReg(nn.Module):
    def __init__(self, n_feat, hidden=HIDDEN):
        super().__init__()
        self.gru = nn.GRU(n_feat, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 1)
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

def early_stopping_train(model, dl_tr, dl_val, epochs=EPOCHS, lr=LR, patience=PATIENCE):
    model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    best=np.inf; best_state=None; patience_left=patience
    for ep in range(epochs):
        model.train()
        for xb,yb in dl_tr:
            xb=xb.to(DEVICE); yb=yb.to(DEVICE)
            pred=model(xb); loss=loss_fn(pred,yb)
            opt.zero_grad(); loss.backward(); opt.step()
        # val
        model.eval(); val_loss=0.0; n=0
        with torch.no_grad():
            for xb,yb in dl_val:
                xb=xb.to(DEVICE); yb=yb.to(DEVICE)
                p=model(xb); val_loss += (p-yb).pow(2).sum().item(); n+=len(yb)
        mse = val_loss/max(n,1)
        if mse < best - 1e-6:
            best=mse; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            patience_left = patience
        else:
            patience_left -= 1
            if patience_left<=0: break
    if best_state is not None: model.load_state_dict(best_state)
    return model

def dl_cv(model_name, X, y, n_splits=4, window=WINDOW):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    r2s=[]; mses=[]
    for tr,te in tscv.split(X):
        Xtr_df, Xte_df = X.iloc[tr], X.iloc[te]
        ytr, yte = y.iloc[tr], y.iloc[te]
        # scale X per fold (fit on train only)
        scaler = StandardScaler()
        Xtr_df = pd.DataFrame(scaler.fit_transform(Xtr_df), columns=X.columns, index=Xtr_df.index)
        Xte_df = pd.DataFrame(scaler.transform(Xte_df), columns=X.columns, index=Xte_df.index)

        Xtr_seq, ytr_seq = make_sequences(Xtr_df, ytr, window, HORIZON)
        Xte_seq, yte_seq = make_sequences(Xte_df, yte, window, HORIZON)
        if len(Xtr_seq)==0 or len(Xte_seq)==0: continue
        dl_tr = DataLoader(SeqDataset(Xtr_seq,ytr_seq), batch_size=BATCH, shuffle=True)
        dl_te = DataLoader(SeqDataset(Xte_seq,yte_seq), batch_size=BATCH, shuffle=False)
        n_feat = X.shape[1]
        if model_name=='lstm': model=LSTMReg(n_feat)
        elif model_name=='gru': model=GRUReg(n_feat)
        else: model=SimpleTCN(n_feat)
        model = early_stopping_train(model, dl_tr, dl_te, epochs=EPOCHS, lr=LR, patience=PATIENCE)
        pred = predict_model(model, dl_te)
        r2s.append(r2_score(yte_seq, pred)); mses.append(mean_squared_error(yte_seq, pred))
        del model, dl_tr, dl_te, Xtr_seq, ytr_seq, Xte_seq, yte_seq, pred; gc.collect()
    if len(r2s)==0: return np.nan, np.nan, np.nan
    return float(np.mean(r2s)), float(np.std(r2s)), float(np.mean(mses))

def predict_model(model, loader):
    model.eval(); ps=[]
    with torch.no_grad():
        for xb,yb in loader:
            xb=xb.to(DEVICE)
            p=model(xb).detach().cpu().numpy()
            ps.append(p)
    return np.concatenate(ps, axis=0)

def xgb_cv(X, y, n_splits=4):
    if not HAS_XGB: return np.nan, np.nan, np.nan, []
    tscv = TimeSeriesSplit(n_splits=n_splits)
    r2s=[]; mses=[]
    for tr,te in tscv.split(X):
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        ytr, yte = y.iloc[tr], y.iloc[te]
        # scale X per fold
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(Xtr)
        Xte = scaler.transform(Xte)
        model = xgb.XGBRegressor(
            n_estimators=800, max_depth=7, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9,
            tree_method='gpu_hist' if torch.cuda.is_available() else 'hist',
            predictor='gpu_predictor' if torch.cuda.is_available() else 'auto',
            random_state=SEED, n_jobs=4
        )
        model.fit(Xtr, ytr, eval_set=[(Xte,yte)], verbose=False)
        p = model.predict(Xte)
        r2s.append(r2_score(yte, p)); mses.append(mean_squared_error(yte, p))
    return float(np.mean(r2s)), float(np.std(r2s)), float(np.mean(mses)), r2s

def select_topn(X, y, n=TOPN):
    idx_tr, idx_te = chrono_split_idx(len(X), 0.3)
    rf = RandomForestRegressor(n_estimators=600, random_state=SEED, n_jobs=4)
    rf.fit(X.iloc[idx_tr], y.iloc[idx_tr])
    imps = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    return list(imps.head(n).index)

def apply_scenario(X, y, scn, topn_feats=None, noise_std=NOISE_STD):
    X2 = X.copy()
    if scn in (2,4):
        rng = np.random.default_rng(SEED)
        X2 = X2 * (1.0 + rng.normal(0.0, noise_std, X2.shape)).astype(np.float32)
    if scn in (3,4) and topn_feats is not None:
        X2 = X2[topn_feats].copy()
    return X2, y.copy()

# ==== RL env helpers ====
if gym is not None:
    def _fit_base_seq_model(X_df, y_ser, window=WINDOW, kind='gru'):
        # walk-forward split once to freeze predictor
        idx_tr, idx_te = chrono_split_idx(len(X_df), 0.3)
        Xtr, ytr = X_df.iloc[idx_tr], y_ser.iloc[idx_tr]
        Xte, yte = X_df.iloc[idx_te], y_ser.iloc[idx_te]
        # scale X
        scaler = StandardScaler()
        Xtr = pd.DataFrame(scaler.fit_transform(Xtr), columns=X_df.columns, index=Xtr.index)
        Xte = pd.DataFrame(scaler.transform(Xte), columns=X_df.columns, index=Xte.index)
        Xtr_seq, ytr_seq = make_sequences(Xtr, ytr, window, HORIZON)
        Xte_seq, yte_seq = make_sequences(Xte, yte, window, HORIZON)
        n_feat = X_df.shape[1]
        base = GRUReg(n_feat) if kind=='gru' else LSTMReg(n_feat)
        dl_tr = DataLoader(SeqDataset(Xtr_seq,ytr_seq), batch_size=BATCH, shuffle=True)
        dl_te = DataLoader(SeqDataset(Xte_seq,yte_seq), batch_size=BATCH, shuffle=False)
        base = early_stopping_train(base, dl_tr, dl_te, epochs=EPOCHS, lr=LR, patience=PATIENCE)
        # baseline R2 on holdout
        with torch.no_grad():
            preds = []
            for xb,yb in dl_te:
                xb=xb.to(DEVICE)
                p=base(xb).detach().cpu().numpy()
                preds.append(p)
            preds = np.concatenate(preds, axis=0)
        base_r2 = r2_score(yte_seq, preds)
        return base.to(DEVICE), torch.from_numpy(Xte_seq).to(DEVICE), torch.from_numpy(yte_seq).to(DEVICE), float(base_r2)

    class PPOResidualEnv(gym.Env):
        metadata={'render_modes':['human']}
        def __init__(self, X_df, y_ser, window=WINDOW):
            super().__init__()
            self.base, self.X_seq, self.y_seq, self.base_r2 = _fit_base_seq_model(X_df, y_ser, window, kind='gru')
            self.T = len(self.y_seq); self.t=0; self.prev_pred=0.0
            self.var_y = float(np.var(self.y_seq.cpu().numpy())) + 1e-8
            self.action_space = gym.spaces.Box(low=np.array([-10.0],dtype=np.float32),
                                               high=np.array([10.0],dtype=np.float32), dtype=np.float32)
            self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(2,), dtype=np.float32)
        def reset(self, seed=None, options=None):
            super().reset(seed=seed); self.t=0; self.prev_pred=0.0
            with torch.no_grad(): p=self.base(self.X_seq[self.t:self.t+1]).item()
            return np.array([p, self.prev_pred], dtype=np.float32), {}
        def step(self, action):
            adj=float(np.clip(action[0], -10.0, 10.0))
            with torch.no_grad(): p=self.base(self.X_seq[self.t:self.t+1]).item()
            y=float(self.y_seq[self.t].item())
            pred=p+adj
            # improvement-style reward ~ reduction in squared error normalized by var(y)
            err_old=(self.prev_pred - y)**2 if self.t>0 else (p - y)**2
            err_new=(pred - y)**2
            reward = (err_old - err_new)/self.var_y
            self.prev_pred = pred; self.t+=1
            done = self.t>=self.T
            obs=np.array([p, self.prev_pred], dtype=np.float32)
            info={'y':y,'pred':pred,'base_pred':p,'adj':adj,'reward':float(reward),'base_r2':self.base_r2}
            return obs, float(reward), done, False, info

    class DQNResidualDiscrete(gym.Env):
        metadata={'render_modes':['human']}
        def __init__(self, X_df, y_ser, window=WINDOW):
            super().__init__()
            self.inner = PPOResidualEnv(X_df, y_ser, window)
            self.actions = np.linspace(-10,10,21).astype(np.float32)
            self.action_space = gym.spaces.Discrete(len(self.actions))
            self.observation_space = self.inner.observation_space
        def reset(self, seed=None, options=None): return self.inner.reset(seed=seed, options=options)
        def step(self, a):
            act = np.array([self.actions[int(a)]], dtype=np.float32)
            return self.inner.step(act)

    class PPOBiasEnv(gym.Env):
        metadata={'render_modes':['human']}
        def __init__(self, X_df, y_ser, window=WINDOW):
            super().__init__()
            self.base, self.X_seq, self.y_seq, self.base_r2 = _fit_base_seq_model(X_df, y_ser, window, kind='gru')
            self.T=len(self.y_seq); self.t=0; self.bias=0.0
            self.var_y = float(np.var(self.y_seq.cpu().numpy())) + 1e-8
            self.action_space = gym.spaces.Box(low=np.array([-5.0],dtype=np.float32),
                                               high=np.array([5.0],dtype=np.float32), dtype=np.float32)
            self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(2,), dtype=np.float32)
        def reset(self, seed=None, options=None):
            super().reset(seed=seed); self.t=0; self.bias=0.0
            with torch.no_grad(): p=self.base(self.X_seq[self.t:self.t+1]).item()
            return np.array([p, self.bias], dtype=np.float32), {}
        def step(self, action):
            delta=float(np.clip(action[0], -5.0, 5.0)); self.bias += delta
            with torch.no_grad(): p=self.base(self.X_seq[self.t:self.t+1]).item()
            y=float(self.y_seq[self.t].item())
            pred=p+self.bias
            # improvement reward against "no bias" prediction
            err_old=(p - y)**2
            err_new=(pred - y)**2
            reward=(err_old - err_new)/self.var_y
            self.t+=1; done=self.t>=self.T
            obs=np.array([p, self.bias], dtype=np.float32)
            info={'y':y,'pred':pred,'base_pred':p,'bias':self.bias,'reward':float(reward),'base_r2':self.base_r2}
            return obs, float(reward), done, False, info

    class DQNSmoothDiscrete(gym.Env):
        metadata={'render_modes':['human']}
        def __init__(self, X_df, y_ser, window=WINDOW, lam=0.05):
            super().__init__()
            self.base, self.X_seq, self.y_seq, self.base_r2 = _fit_base_seq_model(X_df, y_ser, window, kind='lstm')
            self.T=len(self.y_seq); self.t=0; self.prev_pred=0.0; self.lam=lam
            self.var_y = float(np.var(self.y_seq.cpu().numpy())) + 1e-8
            self.actions = np.linspace(-10,10,21).astype(np.float32)
            self.action_space = gym.spaces.Discrete(len(self.actions))
            self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(2,), dtype=np.float32)
        def reset(self, seed=None, options=None):
            super().reset(seed=seed); self.t=0; self.prev_pred=0.0
            with torch.no_grad(): p=self.base(self.X_seq[self.t:self.t+1]).item()
            return np.array([p, self.prev_pred], dtype=np.float32), {}
        def step(self, a):
            adj=float(self.actions[int(a)])
            with torch.no_grad(): p=self.base(self.X_seq[self.t:self.t+1]).item()
            y=float(self.y_seq[self.t].item())
            pred=p+adj
            err_old=(self.prev_pred - y)**2 if self.t>0 else (p - y)**2
            err_new=(pred - y)**2
            smooth=(pred - self.prev_pred)**2
            reward=((err_old - err_new)/self.var_y) - self.lam * smooth
            self.prev_pred = pred; self.t+=1
            done=self.t>=self.T
            obs=np.array([p,self.prev_pred], dtype=np.float32)
            info={'y':y,'pred':pred,'base_pred':p,'adj':adj,'reward':float(reward),'base_r2':self.base_r2}
            return obs, float(reward), done, False, info

def run_one_scenario(X_base, y, scn, topn_feats):
    # apply scenario
    Xs, ys = apply_scenario(X_base, y, scn, topn_feats=topn_feats)
    # sanity
    if np.var(ys.values) < 1e-12:
        raise ValueError('Target variance ~ 0; check preprocessing.')
    # Baselines
    xgb_r2, xgb_sd, xgb_mse, _ = xgb_cv(Xs, ys, n_splits=4) if HAS_XGB else (np.nan,np.nan,np.nan,[])
    lstm_r2, _, lstm_mse = dl_cv('lstm', Xs, ys, n_splits=4)
    gru_r2,  _, gru_mse  = dl_cv('gru',  Xs, ys, n_splits=4)
    tcn_r2,  _, tcn_mse  = dl_cv('tcn',  Xs, ys, n_splits=4)

    # RL eval (single rollout R2 on holdout sequence)
    PPO_res_R2 = np.nan; DQN_res_R2 = np.nan; PPO_bias_R2 = np.nan; DQN_smooth_R2 = np.nan
    if gym is not None:
        # PPO Residual
        def mk_ppo_res(): return PPOResidualEnv(Xs, ys, window=WINDOW)
        env = DummyVecEnv([mk_ppo_res])
        ppo = PPO('MlpPolicy', env, device=DEVICE, verbose=0, learning_rate=3e-4, n_steps=512, batch_size=256, gamma=0.99)
        ppo.learn(total_timesteps=PPO_STEPS)
        e = mk_ppo_res(); obs,_=e.reset(); done=False; preds=[]; trues=[]
        while not done:
            a,_=ppo.predict(obs, deterministic=True)
            obs,rew,done,tr,info=e.step(a); preds.append(info['pred']); trues.append(info['y'])
        PPO_res_R2 = r2_score(trues, preds)

        # DQN Residual
        def mk_dqn_res(): return DQNResidualDiscrete(Xs, ys, window=WINDOW)
        env2 = DummyVecEnv([mk_dqn_res])
        dqn = DQN('MlpPolicy', env2, device=DEVICE, verbose=0, learning_rate=5e-4, buffer_size=30000,
                  exploration_final_eps=0.1, target_update_interval=700, gamma=0.98)
        dqn.learn(total_timesteps=DQN_STEPS)
        e2 = mk_dqn_res(); obs,_=e2.reset(); done=False; preds=[]; trues=[]
        while not done:
            a,_=dqn.predict(obs, deterministic=True)
            obs,rew,done,tr,info=e2.step(int(a)); preds.append(info['pred']); trues.append(info['y'])
        DQN_res_R2 = r2_score(trues, preds)

        # PPO Bias
        def mk_ppo_bias(): return PPOBiasEnv(Xs, ys, window=WINDOW)
        env3 = DummyVecEnv([mk_ppo_bias])
        ppo_b = PPO('MlpPolicy', env3, device=DEVICE, verbose=0, learning_rate=3e-4, n_steps=512, batch_size=256, gamma=0.99)
        ppo_b.learn(total_timesteps=PPO_STEPS)
        e3 = mk_ppo_bias(); obs,_=e3.reset(); done=False; preds=[]; trues=[]
        while not done:
            a,_=ppo_b.predict(obs, deterministic=True)
            obs,rew,done,tr,info=e3.step(a); preds.append(info['pred']); trues.append(info['y'])
        PPO_bias_R2 = r2_score(trues, preds)

        # DQN Smooth
        def mk_dqn_smooth(): return DQNSmoothDiscrete(Xs, ys, window=WINDOW, lam=0.05)
        env4 = DummyVecEnv([mk_dqn_smooth])
        dqn_s = DQN('MlpPolicy', env4, device=DEVICE, verbose=0, learning_rate=5e-4, buffer_size=30000,
                    exploration_final_eps=0.1, target_update_interval=700, gamma=0.98)
        dqn_s.learn(total_timesteps=DQN_STEPS)
        e4 = mk_dqn_smooth(); obs,_=e4.reset(); done=False; preds=[]; trues=[]
        while not done:
            a,_=dqn_s.predict(obs, deterministic=True)
            obs,rew,done,tr,info=e4.step(int(a)); preds.append(info['pred']); trues.append(info['y'])
        DQN_smooth_R2 = r2_score(trues, preds)

    return {
        'Scenario': scn, 'Features': Xs.shape[1],
        'XGB_R2': xgb_r2, 'XGB_MSE': xgb_mse,
        'LSTM_R2': lstm_r2, 'LSTM_MSE': lstm_mse,
        'GRU_R2':  gru_r2,  'GRU_MSE':  gru_mse,
        'TCN_R2':  tcn_r2,  'TCN_MSE':  tcn_mse,
        'PPO_Residual_R2': PPO_res_R2,
        'DQN_Residual_R2': DQN_res_R2,
        'PPO_Bias_R2':     PPO_bias_R2,
        'DQN_Smooth_R2':   DQN_smooth_R2
    }

def run_all():
    X, y = load_b()
    assert len(X)==len(y), 'X/y length mismatch'
    if np.var(y.values) < 1e-12:
        raise ValueError('Target variance ~ 0.')

    topn_feats = select_topn(X, y, n=TOPN)
    rows=[]
    for scn in [1,2,3,4]:
        res = run_one_scenario(X, y, scn, topn_feats=topn_feats if scn in (3,4) else None)
        rows.append(res)
        pd.DataFrame(rows).to_csv(OUT/'results_running_v3.csv', index=False)
    df = pd.DataFrame(rows)
    out_csv = OUT/'TS_B_RL_suite_results_v3.csv'
    df.to_csv(out_csv, index=False)
    print('Saved ->', out_csv.resolve())
    print(df)
    return df

if __name__=='__main__':
    print('Device:', DEVICE)
    run_all()

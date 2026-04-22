import numpy as np, pandas as pd
from pathlib import Path
import optuna, warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge

# ======= CONFIG =======
SEED=42
CV = KFold(n_splits=5, shuffle=True, random_state=SEED)
OUT=Path("a_rl_opt_out"); OUT.mkdir(exist_ok=True)
NOISE_STD=0.05
TOPN_CAND=[3,5,8]
REPEATS=5                # 최종 재학습 평균 횟수
PPO_TRIALS=12            # 시간 급하면 8~10으로
DQN_TRIALS=12
BANDIT_ROUNDS=30

# ======= DATA (A-set, no leakage) =======
def load_a():
    import pandas as pd
    url="https://archive.ics.uci.edu/ml/machine-learning-databases/00242/ENB2012_data.xlsx"
    df=pd.read_excel(url)
    df.columns=["Relative_Compactness","Surface_Area","Wall_Area","Roof_Area",
                "Overall_Height","Orientation","Glazing_Area","Glazing_Area_Distribution",
                "Heating_Load","Cooling_Load"]
    X=df.iloc[:,:8].copy(); yH=df["Heating_Load"].copy(); yC=df["Cooling_Load"].copy()
    return X,yH,yC
X_base,yH,yC=load_a()
FEATURES=X_base.columns.tolist()

def eval_model(model, X, y):
    scores=cross_validate(model, X, y, cv=CV,
                          scoring={"r2":"r2","mse":"neg_mean_squared_error"},
                          n_jobs=-1, return_train_score=False)
    return scores["test_r2"].mean(), scores["test_r2"].std(), -scores["test_mse"].mean()

# ======= scenarios =======
def select_topn(X,y,n):
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.3,random_state=SEED)
    rf=RandomForestRegressor(n_estimators=400,random_state=SEED,n_jobs=-1)
    rf.fit(Xtr,ytr)
    imps=pd.Series(rf.feature_importances_,index=X.columns).sort_values(ascending=False)
    return list(imps.head(n).index)

def best_topn_by_gbr(X,y):
    best=None
    for n in TOPN_CAND:
        feats=select_topn(X,y,n)
        g=GradientBoostingRegressor(n_estimators=400,learning_rate=0.1,max_depth=3,random_state=SEED)
        r2,_,_=eval_model(g,X[feats],y)
        if not best or (r2>best[2]) or (r2==best[2] and n<best[0]): best=(n,feats,r2)
    return best

def apply_scn(X,y,scn,best_feats=None,noise=NOISE_STD):
    X2=X.copy()
    if scn in (2,4):
        rng=np.random.default_rng(SEED)
        X2 = X2*(1.0 + rng.normal(0.0, noise, X2.shape))
    if scn in (3,4) and best_feats is not None:
        X2 = X2[best_feats].copy()
    return X2

# ======= RL envs =======
try:
    import gymnasium as gym
except:
    import gym as gym

class FeatureSelectEnv(gym.Env):
    def __init__(self, X,y,max_steps=16,lam_feat=0.15,lam_var=0.05):
        super().__init__()
        self.X=X.reset_index(drop=True); self.y=y.reset_index(drop=True)
        self.n=self.X.shape[1]; self.max_steps=max_steps; self.lam_feat=lam_feat; self.lam_var=lam_var
        self.observation_space=gym.spaces.Box(0.0,1.0,shape=(self.n+2,),dtype=np.float32)
        self.action_space=gym.spaces.Discrete(self.n+1)
        self.reset()
    def _score(self,cols):
        if not cols: return -1e9,0.0
        g=GradientBoostingRegressor(n_estimators=300,learning_rate=0.06,max_depth=3,random_state=SEED)
        r2,sd,_=eval_model(g,self.X[cols],self.y); return r2,sd
    def reset(self,seed=None,options=None):
        self.mask=np.zeros(self.n,dtype=int); self.steps=0
        self.curr_r2,self.curr_sd=self._score([])
        return self._obs(),{}
    def _obs(self):
        return np.concatenate([self.mask.astype(np.float32),
                               np.array([max(self.curr_r2,-1.0),1.0-self.steps/self.max_steps],dtype=np.float32)])
    def step(self,act):
        done=False; info={}
        if act==self.n: done=True
        else: self.mask[act]=1-self.mask[act]
        cols=[c for i,c in enumerate(self.X.columns) if self.mask[i]==1]
        prev=self.curr_r2
        self.curr_r2,self.curr_sd=self._score(cols)
        self.steps+=1
        if self.steps>=self.max_steps: done=True
        feat_ratio=self.mask.mean()
        reward=(self.curr_r2-prev) - self.lam_feat*feat_ratio - self.lam_var*self.curr_sd
        info["mask"]=self.mask.copy(); info["r2"]=self.curr_r2
        return self._obs(), float(reward), done, False, info

class HparamEnv(gym.Env):
    def __init__(self,X,y,max_steps=10):
        super().__init__(); self.X=X; self.y=y; self.max_steps=max_steps
        self.action_space=gym.spaces.Box(low=np.array([2,0.01,100],dtype=np.float32),
                                         high=np.array([8,0.2,600],dtype=np.float32),dtype=np.float32)
        self.observation_space=gym.spaces.Box(0.0,1.0,shape=(2,),dtype=np.float32)
        self.steps=0; self.last_r2=0.0
    def reset(self,seed=None,options=None):
        self.steps=0; self.last_r2=0.0
        return np.array([0.0,1.0],dtype=np.float32),{}
    def step(self,a):
        d=int(np.clip(a[0],2,8)); lr=float(np.clip(a[1],0.01,0.2)); n=int(np.clip(a[2],100,600))
        g=GradientBoostingRegressor(max_depth=d,learning_rate=lr,n_estimators=n,random_state=SEED)
        r2,sd,_=eval_model(g,self.X,self.y)
        reward=(r2-self.last_r2) - 0.05*sd  # 안정성 보상 포함
        self.last_r2=r2; self.steps+=1
        done=self.steps>=self.max_steps
        obs=np.array([max(self.last_r2,0.0),1.0-self.steps/self.max_steps],dtype=np.float32)
        return obs, float(reward), done, False, {"depth":d,"lr":lr,"n":n,"r2":r2}

# ======= RL training wrappers with Optuna =======
from stable_baselines3 import PPO, DQN
from stable_baselines3.common.vec_env import DummyVecEnv

def tune_ppo(X,y,trial):
    n_steps=trial.suggest_categorical("n_steps",[256,512,1024])
    lr=trial.suggest_float("lr", 1e-4, 5e-3, log=True)
    gamma=trial.suggest_float("gamma",0.95,0.999)
    clip=trial.suggest_float("clip",0.1,0.3)
    batch=trial.suggest_categorical("batch_size",[64,128,256])

    env = DummyVecEnv([lambda: HparamEnv(X,y,max_steps=10)])
    model=PPO("MlpPolicy", env, learning_rate=lr, gamma=gamma, clip_range=clip,
              n_steps=n_steps, batch_size=batch, seed=SEED, device="cuda",verbose=0)
    model.learn(total_timesteps=12000)  # budget
    # 평가: 정책 샘플링 6회 최고 R2
    env_eval=HparamEnv(X,y,max_steps=10)
    best=-1e9
    for _ in range(6):
        obs,_=env_eval.reset(); done=False
        while not done:
            act,_=model.predict(obs, deterministic=False)
            obs,rew,done,tr,info=env_eval.step(act)
        best=max(best, info["r2"])
    return best

def tune_dqn(X,y,trial,n_feat):
    lr=trial.suggest_float("lr", 5e-5, 5e-3, log=True)
    gamma=trial.suggest_float("gamma",0.90,0.999)
    eps_final=trial.suggest_float("exploration_final_eps", 0.01, 0.2)
    buffer=trial.suggest_categorical("buffer",[5000,10000,20000])
    target=trial.suggest_categorical("target_update",[200,400,800])
    max_steps=trial.suggest_categorical("max_steps",[12,16,20])

    env = DummyVecEnv([lambda: FeatureSelectEnv(X,y,max_steps=max_steps,lam_feat=0.12,lam_var=0.04)])
    model=DQN("MlpPolicy", env, learning_rate=lr, gamma=gamma,
              buffer_size=buffer, exploration_final_eps=eps_final,
              target_update_interval=target, seed=SEED, device="cuda",verbose=0)
    model.learn(total_timesteps=15000)

    # greedy rollout → 최종 마스크 성능
    env_single=FeatureSelectEnv(X,y,max_steps=max_steps,lam_feat=0.12,lam_var=0.04)
    obs,_=env_single.reset(); done=False; best_r2=-1e9; best_mask=None
    while not done:
        act,_=model.predict(obs, deterministic=True)
        obs,rew,done,tr,info=env_single.step(int(act))
        if info.get("r2",-1e9)>best_r2: best_r2=info["r2"]; best_mask=info["mask"].copy()
    if best_mask is None: return -1e9
    feats=[c for i,c in enumerate(X.columns) if best_mask[i]==1]
    g=GradientBoostingRegressor(n_estimators=300,learning_rate=0.06,max_depth=3,random_state=SEED)
    r2,_,_=eval_model(g, X[feats] if feats else X.iloc[:,:1], y)
    return r2

# ======= Hybrid (Bandit) =======
ARMS=[
    ("GBR_d3_lr0.1_n400", GradientBoostingRegressor(max_depth=3,learning_rate=0.1,n_estimators=400,random_state=SEED)),
    ("GBR_d3_lr0.06_n400", GradientBoostingRegressor(max_depth=3,learning_rate=0.06,n_estimators=400,random_state=SEED)),
    ("RF_None_n400", RandomForestRegressor(max_depth=None,n_estimators=400,random_state=SEED,n_jobs=-1)),
    ("Ridge_a1.0", Ridge(alpha=1.0,random_state=SEED)),
]
class Thompson:
    def __init__(self,k): self.a=np.ones(k); self.b=np.ones(k)
    def pick(self): return int(np.argmax(np.random.beta(self.a,self.b)))
    def update(self,i,r2):
        r=np.clip((r2+0.1)/1.1,0,1); self.a[i]+=r; self.b[i]+=(1-r)

def run_bandit(X,y,rounds=BANDIT_ROUNDS):
    ts=Thompson(len(ARMS))
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.3,random_state=SEED)
    best=-1e9; best_arm=None
    for t in range(rounds):
        i=ts.pick(); name,model=ARMS[i]
        model.fit(Xtr,ytr); pred=model.predict(Xte)
        r2=r2_score(yte,pred); ts.update(i,r2)
        if r2>best: best, best_arm=r2, name
    return best, best_arm

# ======= Orchestrate: per target × scenario =======
def run_target(target,y):
    # S3/S4용 TopN 선정(누수방지 분할)
    bestN, best_feats, _ = best_topn_by_gbr(X_base,y)
    rows=[]
    for scn in (1,2,3,4):
        feats = best_feats if scn in (3,4) else None
        Xs = apply_scn(X_base,y,scn,best_feats=feats)

        # Baseline
        base=GradientBoostingRegressor(n_estimators=400,learning_rate=0.1,max_depth=3,random_state=SEED)
        base_r2,base_sd,base_mse = eval_model(base,Xs,y)

        # --- Optuna: PPO ---
        def ppo_objective(trial): return tune_ppo(Xs,y,trial)
        ppo_study=optuna.create_study(direction="maximize")
        ppo_study.optimize(ppo_objective, n_trials=PPO_TRIALS, show_progress_bar=False)
        ppo_best=ppo_study.best_value; ppo_params=ppo_study.best_params

        # --- Optuna: DQN ---
        def dqn_objective(trial): return tune_dqn(Xs,y,trial,Xs.shape[1])
        dqn_study=optuna.create_study(direction="maximize")
        dqn_study.optimize(dqn_objective, n_trials=DQN_TRIALS, show_progress_bar=False)
        dqn_best=dqn_study.best_value; dqn_params=dqn_study.best_params

        # --- Bandit ---
        bandit_best, bandit_arm = run_bandit(Xs,y)

        # --- repeats for stability (최종 보고용 평균) ---
        # PPO repeat: best 하이퍼로 재학습 평가
        from stable_baselines3.common.vec_env import DummyVecEnv
        env = DummyVecEnv([lambda: HparamEnv(Xs,y,max_steps=10)])
        def ppo_eval_once():
            model=PPO("MlpPolicy", env, device="cuda",seed=SEED, verbose=0,
                      learning_rate=ppo_params["lr"], gamma=ppo_params["gamma"],
                      clip_range=ppo_params["clip"], n_steps=ppo_params["n_steps"],
                      batch_size=ppo_params["batch_size"])
            model.learn(total_timesteps=14000)
            eval_env=HparamEnv(Xs,y,max_steps=10); best=-1e9
            for _ in range(6):
                obs,_=eval_env.reset(); done=False
                while not done:
                    a,_=model.predict(obs, deterministic=False)
                    obs,rew,done,tr,info=eval_env.step(a)
                best=max(best, info["r2"])
            return best
        ppo_runs=[ppo_eval_once() for _ in range(REPEATS)]
        ppo_mean=float(np.mean(ppo_runs))

        # DQN repeat: best 하이퍼로 재학습 평가
        from stable_baselines3 import DQN as _DQN
        from stable_baselines3.common.vec_env import DummyVecEnv as _Dummy
        def dqn_eval_once():
            env=_Dummy([lambda: FeatureSelectEnv(Xs,y,max_steps=dqn_params["max_steps"],lam_feat=0.12,lam_var=0.04)])
            model=_DQN("MlpPolicy", env, seed=SEED, verbose=0,device="cuda",
                       learning_rate=dqn_params["lr"], gamma=dqn_params["gamma"],
                       buffer_size=dqn_params["buffer"], exploration_final_eps=dqn_params["exploration_final_eps"],
                       target_update_interval=dqn_params["target_update"])
            model.learn(total_timesteps=16000)
            # greedy rollout
            single=FeatureSelectEnv(Xs,y,max_steps=dqn_params["max_steps"],lam_feat=0.12,lam_var=0.04)
            obs,_=single.reset(); done=False; best_r2=-1e9
            while not done:
                a,_=model.predict(obs, deterministic=True)
                obs,rew,done,tr,info=single.step(int(a))
                if info.get("r2",-1e9)>best_r2: best_r2=info["r2"]
            return best_r2
        dqn_runs=[dqn_eval_once() for _ in range(REPEATS)]
        dqn_mean=float(np.mean(dqn_runs))

        rows.append({
            "Target":target,"Scenario":scn,
            "Baseline_R2":base_r2,"Baseline_MSE":base_mse,
            "Bandit_R2":bandit_best,"Bandit_BestArm":bandit_arm,
            "PPO_best_trial_R2":ppo_best,"PPO_mean5_R2":ppo_mean,"PPO_Params":ppo_params,
            "DQN_best_trial_R2":dqn_best,"DQN_mean5_R2":dqn_mean,"DQN_Params":dqn_params,
            "TopN_used": len(feats) if feats else Xs.shape[1]
        })
    df=pd.DataFrame(rows).sort_values(["Target","Scenario"])
    df.to_csv(OUT/f"RL_OPT_summary_{target}.csv",index=False)
    return df

if __name__=="__main__":
    print("▶ Heating...")
    dfH=run_target("Heating_Load", yH); print(dfH)
    print("▶ Cooling...")
    dfC=run_target("Cooling_Load", yC); print(dfC)
    all_df=pd.concat([dfH,dfC],ignore_index=True)
    all_df.to_csv(OUT/"RL_OPT_summary_all.csv",index=False)
    print("Saved ->", (OUT/"RL_OPT_summary_all.csv").resolve())

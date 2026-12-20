"""Leakage-aware regression helpers for campus facility energy usage."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
TARGET = "energy_usage"
ID = "id"
CAT = ["building_id", "building_type", "day_of_week"]
NUM = ["hour", "month", "temperature", "humidity", "occupancy", "previous_usage"]
INPUTS = CAT + NUM
MISSING_COLS = ["temperature", "humidity", "occupancy", "previous_usage"]

def locate_data(root="."):
    """Support the original attachment names and conventional data/train.csv."""
    root = Path(root)
    def find(name):
        choices = [root/"data"/f"{name}.csv", root/f"{name}.csv",
                   root/f"{name}(1).csv", root/"data"/f"{name}(1).csv",
                   root/"upload"/f"{name}(1).csv"]
        for p in choices:
            if p.exists(): return p
        raise FileNotFoundError(f"Place {name}.csv in {root/'data'} (original {name}(1).csv also accepted).")
    return find("train"), find("test")

def load_data(root="."):
    train_path, test_path = locate_data(root)
    train, test = pd.read_csv(train_path), pd.read_csv(test_path)
    for name, frame in [("train", train), ("test", test)]:
        required = [ID] + INPUTS + ([TARGET] if name == "train" else [])
        absent = set(required) - set(frame.columns)
        if absent: raise ValueError(f"{name} missing columns: {sorted(absent)}")
        if frame[ID].isna().any() or not frame[ID].is_unique:
            raise ValueError(f"{name} IDs must be non-null and unique")
        if not frame.hour.between(0, 23).all() or not frame.month.between(1,12).all():
            raise ValueError(f"{name}: invalid hour/month")
        if not frame.humidity.dropna().between(0,100).all():
            raise ValueError(f"{name}: invalid relative humidity")
        for c in ["occupancy", "previous_usage"]:
            if (frame[c].dropna() < 0).any(): raise ValueError(f"{name}: negative {c}")
    if train[TARGET].isna().any() or (train[TARGET]<0).any():
        raise ValueError("Target must be non-missing and non-negative")
    if set(train[ID]) & set(test[ID]):
        raise ValueError("Train and test IDs overlap")
    return train, test

def features(X, use_previous=True, linear=False):
    """Deterministic features; no learned statistics, target values, or ID."""
    X = X.copy()
    if not use_previous: X = X.drop(columns="previous_usage", errors="ignore")
    h, m = X.hour, X.month
    for name, value, period in [("hour",h,24),("month",m-1,12)]:
        for harmonic in [1,2]:
            X[f"{name}_sin{harmonic}"] = np.sin(2*np.pi*harmonic*value/period)
            X[f"{name}_cos{harmonic}"] = np.cos(2*np.pi*harmonic*value/period)
    X["weekend"] = X.day_of_week.isin(["Saturday","Sunday"]).astype(int)
    X["business_hours"] = ((h>=8)&(h<18)).astype(int)
    X["evening"] = ((h>=18)&(h<23)).astype(int)
    X["cooling_proxy"] = (X.temperature-26).clip(lower=0)
    X["occupancy_log"] = np.log1p(X.occupancy)
    X["occupied_hours"] = X.occupancy*X.business_hours
    X["weekend_occupancy"] = X.occupancy*X.weekend
    X["temp_humidity"] = (X.temperature-28)*(X.humidity-78)
    if linear:
        # Facility-specific occupancy and schedule effects, accounting for
        # different building types' loads. Category interactions are fixed
        # strings; unseen categories are handled by OneHotEncoder.
        X["building_hour"] = X.building_id.astype(str)+"_"+h.astype(str)
        X["building_weekend"] = X.building_id.astype(str)+"_"+X.weekend.astype(str)
        X["type_hour"] = X.building_type.astype(str)+"_"+h.astype(str)
    return X

def preprocessor(frame, scale=False):
    categorical = frame.select_dtypes(include=["object","string","category"]).columns.tolist()
    numeric = [c for c in frame.columns if c not in categorical]
    steps = [("imputer",SimpleImputer(strategy="median",add_indicator=True))]
    if scale: steps.append(("scale",StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(steps), numeric),
        ("cat", Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),
                          ("onehot",OneHotEncoder(handle_unknown="ignore",sparse_output=False))]), categorical)
    ], remainder="drop", sparse_threshold=0)

class EnergyRegressor(RegressorMixin, BaseEstimator):
    """Use a dedicated fallback if previous_usage is absent.
    Full model trains on observed previous readings; fallback trains on all rows.
    Both imputers/encoders are independently fitted on the training partition.
    """
    def __init__(self, kind="ridge", random_state=SEED):
        self.kind = kind
        self.random_state = random_state

    def _build(self, frame):
        if self.kind == "ridge":
            model = Ridge(alpha=5.0)
        elif self.kind == "extra_trees":
            model = ExtraTreesRegressor(n_estimators=100,min_samples_leaf=5,
                                        max_features=.85,n_jobs=2,random_state=self.random_state)
        elif self.kind == "hist_gradient":
            model = HistGradientBoostingRegressor(max_iter=220, learning_rate=.065,
                       max_leaf_nodes=20, l2_regularization=2, min_samples_leaf=25,
                       random_state=self.random_state)
        else: raise ValueError(f"Unknown kind {self.kind}")
        return Pipeline([("preprocess",preprocessor(frame,scale=self.kind=="ridge")),("model",model)])

    def fit(self, X, y):
        X = X[INPUTS]
        y = np.asarray(y)
        obs = X.previous_usage.notna().to_numpy()
        linear = self.kind=="ridge"
        fallback = features(X,False,linear)
        self.fallback_ = self._build(fallback).fit(fallback,y)
        if obs.any():
            full = features(X.loc[obs],True,linear)
            self.full_ = self._build(full).fit(full,y[obs])
        else: self.full_ = None
        return self

    def predict(self, X):
        X = X[INPUTS]
        obs = X.previous_usage.notna().to_numpy() if self.full_ is not None else np.zeros(len(X),dtype=bool)
        out = np.empty(len(X))
        linear = self.kind=="ridge"
        if obs.any(): out[obs] = self.full_.predict(features(X.loc[obs],True,linear))
        if (~obs).any(): out[~obs] = self.fallback_.predict(features(X.loc[~obs],False,linear))
        return np.maximum(out,0)

class PersistenceRegressor:
    """Previous usage when known; training building mean otherwise."""
    def fit(self,X,y):
        self.mean_=float(np.mean(y))
        frame=pd.DataFrame({"building":X.building_id.to_numpy(),"y":np.asarray(y)})
        self.building_means_=frame.groupby("building").y.mean()
        return self
    def predict(self,X):
        return X.previous_usage.fillna(X.building_id.map(self.building_means_)).fillna(self.mean_).to_numpy()

class BlendRegressor(RegressorMixin, BaseEstimator):
    """Equal-weight blend; weights fixed before evaluation."""
    def __init__(self, random_state=SEED):
        self.random_state=random_state
    def fit(self, X, y):
        self.ridge_=EnergyRegressor("ridge",self.random_state).fit(X,y)
        self.hgb_=EnergyRegressor("hist_gradient",self.random_state).fit(X,y)
        return self
    def predict(self, X):
        return (self.ridge_.predict(X)+self.hgb_.predict(X))/2

def make_models():
    return {
        "Mean baseline": DummyRegressor(strategy="mean"),
        "Persistence baseline": PersistenceRegressor(),
        "Ridge (engineered + fallback)": EnergyRegressor("ridge"),
        "Extra Trees (engineered + fallback)": EnergyRegressor("extra_trees"),
        "Histogram Gradient Boosting (fallback)": EnergyRegressor("hist_gradient"),
        "Ridge + HGB blend": BlendRegressor(),
    }

def metrics(y, pred):
    return {"MAE":mean_absolute_error(y,pred),"RMSE":root_mean_squared_error(y,pred),"R2":r2_score(y,pred)}

def stress_mask(X, target_rates, seed=SEED):
    """Randomly hide observed entries until each column reaches test missing rate.
    Does not use test labels or validation targets; a sensitivity test, not test-score estimate.
    """
    rng=np.random.default_rng(seed)
    out=X.copy()
    for col in MISSING_COLS:
        missing=int(out[col].isna().sum())
        desired=int(round(float(target_rates[col])*len(out)))
        candidates=np.flatnonzero(out[col].notna().to_numpy())
        n=min(len(candidates),max(0,desired-missing))
        if n: out.iloc[rng.choice(candidates,n,replace=False),out.columns.get_loc(col)] = np.nan
    return out

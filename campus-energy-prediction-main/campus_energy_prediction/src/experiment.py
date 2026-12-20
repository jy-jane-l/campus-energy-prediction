"""Experiment orchestration shared by the notebook and CLI."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from .energy import INPUTS, TARGET, SEED, MISSING_COLS, make_models, metrics, stress_mask

def split_development(train):
    return train_test_split(np.arange(len(train)), test_size=.2,
                            random_state=SEED,stratify=train.building_id)

def compare_models(train,test,dev):
    X,y=train[INPUTS],train[TARGET]
    rates=test[MISSING_COLS].isna().mean()
    folds=StratifiedKFold(n_splits=3,shuffle=True,random_state=SEED)
    rows=[]
    for name, model in make_models().items():
        for fold,(a,b) in enumerate(folds.split(X.iloc[dev],X.iloc[dev].building_id)):
            tr,va=dev[a],dev[b]
            model.fit(X.iloc[tr],y.iloc[tr])
            x=X.iloc[va]
            for scenario,frame in [("original",x),("stress",stress_mask(x,rates,SEED+fold))]:
                rows.append({"Model":name,"Fold":fold+1,"Scenario":scenario,
                             **metrics(y.iloc[va],model.predict(frame))})
    return pd.DataFrame(rows)

def select_model(cv_results):
    stress=cv_results.loc[cv_results.Scenario=="stress"]
    ranked=stress.groupby("Model").RMSE.mean().sort_values()
    return ranked.index[0], ranked

def heldout_evaluation(train,test,dev,hold,model_name):
    X,y=train[INPUTS],train[TARGET]
    model=make_models()[model_name].fit(X.iloc[dev],y.iloc[dev])
    baseline=make_models()["Persistence baseline"].fit(X.iloc[dev],y.iloc[dev])
    hold_x=X.iloc[hold]
    stress_x=stress_mask(hold_x,test[MISSING_COLS].isna().mean(),SEED+99)
    rows=[]
    for stage,frame in [("original",hold_x),("stress",stress_x)]:
        for name,est in [(model_name,model),("Persistence baseline",baseline)]:
            rows.append({"Model":name,"Scenario":stage,**metrics(y.iloc[hold],est.predict(frame))})
    return pd.DataFrame(rows),model.predict(hold_x),model.predict(stress_x),stress_x

def create_submission(train,test,model_name):
    model=make_models()[model_name].fit(train[INPUTS],train[TARGET])
    predictions=model.predict(test[INPUTS])
    if len(predictions)!=len(test) or not np.isfinite(predictions).all() or (predictions<0).any():
        raise ValueError("Invalid predictions")
    return model,pd.DataFrame({"id":test.id,"energy_usage":predictions})

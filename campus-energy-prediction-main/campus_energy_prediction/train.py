"""Usage: python train.py --data-root . --output artifacts"""
import argparse
import json
from pathlib import Path
import joblib
from src.energy import load_data
from src.experiment import split_development, compare_models, select_model, heldout_evaluation, create_submission

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root",default=".")
    p.add_argument("--output",default="artifacts")
    args=p.parse_args()
    output=Path(args.output); output.mkdir(parents=True,exist_ok=True)
    train,test=load_data(args.data_root)
    dev,hold=split_development(train)
    cv=compare_models(train,test,dev)
    name,rank=select_model(cv)
    scores,_,_,_=heldout_evaluation(train,test,dev,hold,name)
    model,submission=create_submission(train,test,name)
    cv.to_csv(output/"cv_metrics.csv",index=False)
    scores.to_csv(output/"holdout_metrics.csv",index=False)
    submission.to_csv(output/"submission.csv",index=False)
    joblib.dump(model,output/"model.joblib",compress=3)
    (output/"experiment.json").write_text(json.dumps({"selected_model":name,"seed":42,
       "train_rows":len(train),"test_rows":len(test),"development_rows":len(dev),
       "holdout_rows":len(hold),"selection_metric":"mean stress CV RMSE"},indent=2)+"\n")
    print(rank.to_string()); print(scores.to_string(index=False))
    print(f"Saved {len(submission)} predictions to {output}")
if __name__=="__main__": main()

"""Generate predictions for new CSV data using the trusted, locally trained model."""
from pathlib import Path
import argparse
import joblib
import numpy as np
import pandas as pd
from src.energy import INPUTS

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",default="artifacts/model.joblib")
    p.add_argument("--input",required=True)
    p.add_argument("--output",default="predictions.csv")
    args=p.parse_args()
    data=pd.read_csv(args.input)
    missing=set(["id"]+INPUTS)-set(data.columns)
    if missing: raise ValueError(f"Missing columns: {missing}")
    if data.id.isna().any() or not data.id.is_unique: raise ValueError("IDs must be unique and non-null")
    # Only load joblib artifacts you trust: pickle-based formats can execute code.
    model=joblib.load(args.model)
    pred=model.predict(data[INPUTS])
    if not np.isfinite(pred).all() or (pred<0).any(): raise ValueError("Invalid predictions")
    output=Path(args.output); output.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame({"id":data.id,"energy_usage":pred}).to_csv(output,index=False)
    print(f"Wrote {len(data)} predictions to {output}")
if __name__=="__main__": main()

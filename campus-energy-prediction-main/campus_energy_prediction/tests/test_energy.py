import unittest
import numpy as np
import pandas as pd
from src.energy import INPUTS, MISSING_COLS, EnergyRegressor, PersistenceRegressor, features, stress_mask

def fixture():
    rng=np.random.default_rng(42)
    n=100
    X=pd.DataFrame({
        "building_id":np.resize(["A","B"],n),"building_type":np.resize(["Science","Library"],n),
        "day_of_week":np.resize(["Monday","Sunday"],n),"hour":rng.integers(0,24,n),
        "month":rng.integers(1,13,n),"temperature":rng.uniform(24,34,n),
        "humidity":rng.uniform(60,90,n),"occupancy":rng.integers(0,200,n).astype(float),
        "previous_usage":rng.uniform(20,80,n)})
    y=X.previous_usage.to_numpy()+rng.normal(0,2,n)
    return X,y

class TestEnergy(unittest.TestCase):
    def test_features_do_not_use_id_or_target(self):
        X,_=fixture()
        F=features(X[INPUTS],use_previous=False,linear=True)
        self.assertNotIn("previous_usage",F.columns)
        self.assertNotIn("id",F.columns)
        self.assertNotIn("energy_usage",F.columns)
        self.assertIn("hour_sin1",F.columns)

    def test_missing_readings_and_unseen_building(self):
        X,y=fixture()
        model=EnergyRegressor("ridge").fit(X,y)
        new=X.iloc[:5].copy()
        new.loc[new.index[0],"previous_usage"]=np.nan
        new.loc[new.index[1],"temperature"]=np.nan
        new.loc[new.index[2],"building_id"]="UNKNOWN"
        prediction=model.predict(new)
        self.assertEqual(prediction.shape,(5,))
        self.assertTrue(np.isfinite(prediction).all())
        self.assertTrue((prediction>=0).all())

    def test_stress_mask_is_reproducible_and_nonmutating(self):
        X,_=fixture()
        rates=pd.Series(.1,index=MISSING_COLS)
        a=stress_mask(X,rates,42)
        b=stress_mask(X,rates,42)
        pd.testing.assert_frame_equal(a,b)
        self.assertTrue((a[MISSING_COLS].isna().sum()==10).all())
        self.assertFalse(X[MISSING_COLS].isna().any().any())

    def test_persistence_baseline(self):
        X,y=fixture()
        algorithm=PersistenceRegressor().fit(X,y)
        self.assertAlmostEqual(algorithm.predict(X.iloc[:1])[0],X.previous_usage.iloc[0])
        new=X.iloc[:1].copy()
        new["previous_usage"]=np.nan
        self.assertTrue(np.isfinite(algorithm.predict(new)).all())

if __name__=="__main__": unittest.main()

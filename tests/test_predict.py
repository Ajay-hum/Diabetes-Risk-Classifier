
from src.predict import predict_single
from src import preprocessing as prep
def test_predict_single():
    df = prep.load_data  if False else None
    # Build tiny pipeline objects
    import pandas as pd
    df = pd.DataFrame({'Glucose':[110],'BMI':[22],'Age':[30]})
    preprocessors = prep.build_preprocessors(df)
    artifacts = {'lr': None, 'preprocessors': preprocessors}
    class FakeModel:
        def predict_proba(self, X):
            import numpy as np
            return np.array([[0.2, 0.8]])
    artifacts['lr'] = FakeModel()
    sample = {'Glucose':110,'BMI':22,'Age':30}
    out = predict_single(sample, artifacts)
    assert 'prediction' in out and 'probability' in out
    assert 0 <= out['probability'] <= 1

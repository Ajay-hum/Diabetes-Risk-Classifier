
import pandas as pd
from src import preprocessing as prep
def test_replace_zeros_as_missing():
    df = pd.DataFrame({'Glucose':[0,120],'BMI':[0,25],'Age':[30,40]})
    out = prep.replace_zeros_as_missing(df)
    assert pd.isna(out.loc[0,'Glucose'])
    assert pd.isna(out.loc[0,'BMI'])
def test_build_preprocessors_and_preprocess():
    df = pd.DataFrame({'Glucose':[110,120],'BMI':[22,25],'Age':[30,40]})
    preprocessors = prep.build_preprocessors(df)
    processed = prep.preprocess(df, preprocessors)
    assert processed.shape == df.shape

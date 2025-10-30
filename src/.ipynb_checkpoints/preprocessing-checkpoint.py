
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

ZERO_AS_MISSING = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

def load_data(path):
    df = pd.read_csv(path)
    return df

def replace_zeros_as_missing(df):
    df = df.copy()
    for c in ZERO_AS_MISSING:
        if c in df.columns:
            df[c] = df[c].replace(0, np.nan)
    return df

def get_numeric_and_categorical(df):
    num = df.select_dtypes(include=[np.number]).columns.tolist()
    cat = df.select_dtypes(exclude=[np.number]).columns.tolist()
    return num, cat

def build_preprocessors(df):
    num_cols, cat_cols = get_numeric_and_categorical(df)
    num_imputer = SimpleImputer(strategy='median')
    num_imputer.fit(df[num_cols])
    scaler = StandardScaler()
    scaler.fit(df[num_cols])
    return {'num_cols': num_cols, 'cat_cols': cat_cols, 'num_imputer': num_imputer, 'scaler': scaler}

def preprocess(df, preprocessors):
    df = df.copy()
    num_cols = preprocessors['num_cols']
    cat_cols = preprocessors['cat_cols']
    num_imputer = preprocessors['num_imputer']
    scaler = preprocessors['scaler']
    # Impute numeric
    df[num_cols] = num_imputer.transform(df[num_cols])
    # One-hot encode categorical (if any)
    if len(cat_cols) > 0:
        df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    # Scale numeric features
    df[num_cols] = scaler.transform(df[num_cols])
    return df

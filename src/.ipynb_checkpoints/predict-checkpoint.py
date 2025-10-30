
import joblib, pandas as pd
from src import preprocessing as prep

def load_artifacts(models_dir='models'):
    lr = joblib.load(f'{models_dir}/logistic_regression.joblib')
    rf = joblib.load(f'{models_dir}/random_forest.joblib')
    preprocessors = joblib.load(f'{models_dir}/preprocessors.joblib')
    return {'lr': lr, 'rf': rf, 'preprocessors': preprocessors}

def predict_single(sample_dict, artifacts):
    df = pd.DataFrame([sample_dict])
    df = prep.replace_zeros_as_missing(df)
    preprocessors = artifacts['preprocessors']
    processed = prep.preprocess(df.iloc[:, :], preprocessors)
    lr = artifacts['lr']
    prob = lr.predict_proba(processed)[:,1][0]
    pred = int(prob >= 0.5)
    return {'prediction': pred, 'probability': float(prob)}

if __name__ == '__main__':
    import argparse, json
    parser = argparse.ArgumentParser()
    parser.add_argument('--models-dir', default='models')
    parser.add_argument('--sample', help='JSON string of feature values', required=False)
    args = parser.parse_args()
    artifacts = load_artifacts(args.models_dir)
    if args.sample:
        sample = json.loads(args.sample)
        print(predict_single(sample, artifacts))
    else:
        print('Provide --sample to predict.')

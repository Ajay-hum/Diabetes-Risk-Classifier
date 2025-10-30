
import argparse, os, joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score)
from src import preprocessing as prep

def main(data_path, out_dir, test_size=0.2, random_state=42):
    os.makedirs(out_dir, exist_ok=True)
    df = prep.load_data(data_path)
    df = prep.replace_zeros_as_missing(df)
    # Assume target column is 'Outcome' or last column
    target = 'Outcome' if 'Outcome' in df.columns else df.columns[-1]
    X = df.drop(columns=[target])
    y = df[target].astype(int)
    preprocessors = prep.build_preprocessors(X)
    X_pre = prep.preprocess(X, preprocessors)
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X_pre, y, test_size=test_size, stratify=y, random_state=random_state)
    # Models
    lr = LogisticRegression(max_iter=1000, random_state=random_state)
    rf = RandomForestClassifier(n_estimators=200, random_state=random_state)
    lr.fit(X_train, y_train)
    rf.fit(X_train, y_train)
    # Evaluate on test set
    def eval_model(m, X, y):
        preds = m.predict(X)
        probs = m.predict_proba(X)[:,1]
        return {
            'accuracy': accuracy_score(y, preds),
            'precision': precision_score(y, preds, zero_division=0),
            'recall': recall_score(y, preds, zero_division=0),
            'f1': f1_score(y, preds, zero_division=0),
            'roc_auc': roc_auc_score(y, probs)
        }
    results = {'LogisticRegression': eval_model(lr, X_test, y_test),
               'RandomForest': eval_model(rf, X_test, y_test)}
    # Save models and preprocessors
    joblib.dump(lr, os.path.join(out_dir, 'logistic_regression.joblib'))
    joblib.dump(rf, os.path.join(out_dir, 'random_forest.joblib'))
    joblib.dump(preprocessors, os.path.join(out_dir, 'preprocessors.joblib'))
    # Save results csv
    pd.DataFrame(results).T.to_csv(os.path.join(out_dir, 'model_results.csv'))
    print('Training complete. Artifacts saved to', out_dir)
    print(pd.DataFrame(results).T)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', required=True)
    parser.add_argument('--out-dir', default='models')
    args = parser.parse_args()
    main(args.data_path, args.out_dir)

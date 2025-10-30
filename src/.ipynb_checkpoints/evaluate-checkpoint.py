
import joblib, os
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt

def evaluate_model(model_path, X_test, y_test, out_dir='reports', model_name='model'):
    os.makedirs(out_dir, exist_ok=True)
    model = joblib.load(model_path)
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:,1]
    report = classification_report(y_test, preds, output_dict=True)
    cm = confusion_matrix(y_test, preds)
    fpr, tpr, _ = roc_curve(y_test, probs)
    roc_auc = auc(fpr, tpr)
    pd.DataFrame(report).transpose().to_csv(os.path.join(out_dir, f'{model_name}_classification_report.csv'))
    pd.DataFrame(cm).to_csv(os.path.join(out_dir, f'{model_name}_confusion_matrix.csv'))
    # ROC plot
    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr)
    plt.plot([0,1],[0,1],'--')
    plt.title(f'ROC Curve - {model_name} (AUC={roc_auc:.3f})')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f'{model_name}_roc.png'))
    plt.close()
    return {'roc_auc': roc_auc, 'report': report}

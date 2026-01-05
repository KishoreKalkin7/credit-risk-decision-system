import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import pickle
import os

class CreditRiskModel:
    def __init__(self, model_type='xgboost'):
        self.model_type = model_type
        self.pipeline = None
        self.model = None
        
    def build_pipeline(self):
        # Preprocessing
        # Simple imputation for safety, though data should be clean
        # Scaling is important for LR, less so for Trees but good practice
        steps = [
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]
        
        if self.model_type == 'logistic':
            self.model = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
            steps.append(('classifier', self.model))
        elif self.model_type == 'xgboost':
            self.model = XGBClassifier(
                scale_pos_weight=4, # approx 20% default rate, so 1:4 ratio
                n_estimators=100,
                max_depth=4,
                learning_rate=0.1,
                random_state=42,
                eval_metric='logloss'
            )
            # XGBoost handles scaling internally mostly, but pipeline consistency is fine
            # Actually XGB doesn't need scaling, but it hurts nothing.
            steps.append(('classifier', self.model))
        else:
            raise ValueError("Unknown model type")
            
        self.pipeline = Pipeline(steps)
        
    def train(self, X, y):
        if self.pipeline is None:
            self.build_pipeline()
        self.pipeline.fit(X, y)
        
    def predict(self, X):
        return self.pipeline.predict(X)
        
    def predict_proba(self, X):
        return self.pipeline.predict_proba(X)[:, 1]
        
    def evaluate(self, X_test, y_test):
        probs = self.predict_proba(X_test)
        preds = self.predict(X_test)
        
        auc = roc_auc_score(y_test, probs)
        acc = accuracy_score(y_test, preds)
        
        # KS Statistic calculation
        # Sort by probability
        res = pd.DataFrame({'y': y_test, 'p': probs})
        res = res.sort_values('p', ascending=False)
        res['cum_event'] = res['y'].cumsum() / res['y'].sum()
        res['cum_non_event'] = (1-res['y']).cumsum() / (1-res['y']).sum()
        ks = (res['cum_event'] - res['cum_non_event']).abs().max()
        
        return {
            'auc': auc,
            'ks': ks,
            'accuracy': acc,
            'confusion_matrix': confusion_matrix(y_test, preds).tolist()
        }

    def save(self, filepath):
        with open(filepath, 'wb') as f:
            pickle.dump(self.pipeline, f)

def train_and_evaluate(df):
    # Prepare data
    # Drop non-feature columns AND sensitive attributes for fairness
    drop_cols = ['id', 'default', 'sex', 'education', 'marriage', 'age']
    
    # We want to keep sensitive attributes for the test set evaluation (fairness audit)
    # So we split first, then drop from X_train/X_test used for model, 
    # but keep a reference to them for the fairness auditor.
    
    # Actually, simpler: create X with all, split, then create X_model by dropping.
    all_cols = [c for c in df.columns if c not in ['id', 'default']]
    X_all = df[all_cols]
    y = df['default']
    
    X_train_all, X_test_all, y_train, y_test = train_test_split(X_all, y, test_size=0.3, stratify=y, random_state=42)
    
    # Drop sensitive for training
    sensitive_cols = ['sex', 'education', 'marriage', 'age']
    X_train = X_train_all.drop(sensitive_cols, axis=1)
    X_test = X_test_all.drop(sensitive_cols, axis=1)
    
    # 1. Logistic Regression (Baseline)
    print("Training Logistic Regression...")
    lr = CreditRiskModel('logistic')
    lr.train(X_train, y_train)
    lr_metrics = lr.evaluate(X_test, y_test)
    print("LR Metrics:", lr_metrics)
    
    # 2. XGBoost (Challenger)
    print("\nTraining XGBoost...")
    xgb = CreditRiskModel('xgboost')
    xgb.train(X_train, y_train)
    xgb_metrics = xgb.evaluate(X_test, y_test)
    print("XGB Metrics:", xgb_metrics)
    
    # Selection Logic:
    # If XGB AUC > LR AUC + threshold (e.g. 0.02), pick XGB. Else LR for simplicity.
    # Here typically XGB wins significantly.
    
    best_model = xgb if xgb_metrics['auc'] > lr_metrics['auc'] else lr
    print(f"\nSelected Model: {best_model.model_type.upper()}")
    
    # Save best model
    os.makedirs('models', exist_ok=True)
    best_model.save('models/best_model.pkl')
    
    # Also save the test set including sensitive attributes for fairness/explainability use
    # But later we need to remember to DROP them before prediction.
    test_data = X_test_all.copy()
    test_data['default'] = y_test
    test_data.to_csv('data/processed/test_set.csv', index=False)
    
    return best_model

if __name__ == "__main__":
    from data_loader import load_data
    from features import create_behavioral_features
    
    # Create processed data dir if not exists (though created in step 10, check again)
    os.makedirs('data/processed', exist_ok=True)

    print("Loading data...")
    path = os.path.join("data", "raw", "default of credit card clients.xls")
    df_raw = load_data(path)
    
    print("Engineering features...")
    df_eng = create_behavioral_features(df_raw)
    
    train_and_evaluate(df_eng)

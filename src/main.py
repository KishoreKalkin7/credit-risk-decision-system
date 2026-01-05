import pandas as pd
import os
import pickle
from data_loader import load_data
from features import create_behavioral_features
from models import CreditRiskModel
from explainability import Explainer
from decision_engine import DecisionEngine
from fairness import FairnessAuditor

def run_pipeline():
    print(">>> Starting Credit Risk Pipeline")
    
    # 1. Load & Process
    print("\n[Phase 1] Loading Data...")
    df_raw = load_data('data/raw/default of credit card clients.xls')
    df_eng = create_behavioral_features(df_raw)
    
    # Load test set (created during training) for demo purposes
    # Or split again to be consistent
    if os.path.exists('data/processed/test_set.csv'):
        df_test = pd.read_csv('data/processed/test_set.csv')
        y_test = df_test['default']
        X_test = df_test.drop('default', axis=1)
    else:
        # Fallback if training wasn't run separately
        print("Model not found/Test set missing. Run src/models.py first.")
        return

    # 2. Load Model
    print("\n[Phase 2] Loading Model...")
    # Wrap the pickle in our manager class if needed, or use directly
    # Our DecisionEngine expects a class with predict_proba
    class ModelWrapper:
        def __init__(self, path):
            with open(path, 'rb') as f:
                self.pipe = pickle.load(f)
        def predict_proba(self, X):
            return self.pipe.predict_proba(X)[:, 1]
            
    model_wrapper = ModelWrapper('models/best_model.pkl')
    
    # 3. Explainability Init
    print("\n[Phase 3] Initializing Explainer...")
    # SENSITIVE COLS MUST BE DROPPED for Model/Explainer
    sensitive_cols = ['sex', 'education', 'marriage', 'age']
    X_model = X_test.drop(sensitive_cols, axis=1) # columns the model expects
    
    explainer = Explainer('models/best_model.pkl', X_model.iloc[:100])
    
    # 4. Fraud Detection (Phase 8)
    print("\n[Phase 8] Running Fraud Detection...")
    from fraud import FraudDetector
    # Train fraud detector on 'normal' behavior (using full dataset or train set)
    # We use X_train_all (need to reconstruct split to get it or just use df_eng)
    # Let's use df_eng for fitting (unsupervised)
    features_all = df_eng.drop(['id', 'default', 'sex', 'education', 'marriage', 'age'], axis=1)
    fraud_model = FraudDetector(contamination=0.01)
    fraud_model.fit(features_all)
    
    # Predict on sample
    # Define features_sample first!
    features_sample = X_model.iloc[:20]
    fraud_results = fraud_model.predict(features_sample)
    
    # 5. Decision Engine
    print("\n[Phase 5] Running Decision Engine on Test Sample (First 20)...")
    engine = DecisionEngine(model_wrapper, explainer)
    
    decisions = engine.decide(features_sample)
    
    # Merge Fraud Results
    decisions['is_fraud_suspect'] = fraud_results['is_anomaly'].values
    # If fraud, force Reject?
    decisions.loc[decisions['is_fraud_suspect'], 'final_action'] = 'Reject'
    decisions.loc[decisions['is_fraud_suspect'], 'risk_band'] = 'Fraud Suspect'
    # Add fraud reason
    for idx in decisions[decisions['is_fraud_suspect']].index:
        reasons = decisions.at[idx, 'reasons']
        reasons.insert(0, "FRAUD ALERT: Anomalous behavior pattern detected")
        decisions.at[idx, 'reasons'] = reasons
    
    print("Sample Decisions:")
    print(decisions[['risk_band', 'final_action', 'reasons']].head())
    
    # Save decisions
    decisions.to_csv('data/processed/decisions_sample.csv', index=False)
    
    # 6. Monitoring (Phase 6)
    print("\n[Phase 6] Checking for Drift (PSI)...")
    from monitoring import DriftMonitor
    # We need reference probabilities (Training set).
    # Re-running prediction on training set is expensive here, but let's do it for demo or assume stored.
    # We'll use the 'test' set as 'new' and a subset of it as 'reference' for generic demo,
    # OR better: Predict on a chunk of data as reference.
    # Let's split features_all:
    ref_features = features_all.iloc[:5000] # Imagine this is old data
    curr_features = features_all.iloc[5000:6000] # Imagine this is new data
    
    ref_probs = model_wrapper.predict_proba(ref_features)
    curr_probs = model_wrapper.predict_proba(curr_features)
    
    monitor = DriftMonitor(ref_probs)
    drift_result = monitor.check_drift(curr_probs)
    print(f"Drift Status: {drift_result['status']} (PSI: {drift_result['psi']:.4f})")
    
    # 7. Fairness Check
    print("\n[Phase 4] Running Fairness Audit...")
    # Fairness needs SENSITIVE columns (in X_test) and PREDICTIONS (from X_model)
    if 'sex' in X_test.columns:
        probs = model_wrapper.predict_proba(X_test.drop(sensitive_cols, axis=1))
        auditor = FairnessAuditor(X_test, y_test, probs)
        report = auditor.run_suite()
        print("Fairness Report:", report)
        
    print("\n>>> Pipeline Completed Successfully.")

if __name__ == "__main__":
    run_pipeline()

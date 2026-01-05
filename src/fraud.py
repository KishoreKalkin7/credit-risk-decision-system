from sklearn.ensemble import IsolationForest
import pandas as pd

class FraudDetector:
    def __init__(self, contamination=0.01):
        self.model = IsolationForest(contamination=contamination, random_state=42, n_jobs=-1)
        self.is_fitted = False
        
    def fit(self, X):
        self.model.fit(X)
        self.is_fitted = True
        
    def predict(self, X):
        if not self.is_fitted:
            raise ValueError("Fraud detector not fitted")
        
        # -1 is anomaly (fraud), 1 is normal
        preds = self.model.predict(X)
        scores = self.model.decision_function(X) # lower is more abnormal
        
        return pd.DataFrame({
            'fraud_score': -scores, # invert so higher is more anomalous
            'is_anomaly': preds == -1
        })

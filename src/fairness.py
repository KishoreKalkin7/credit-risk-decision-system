import pandas as pd
import numpy as np

class FairnessAuditor:
    def __init__(self, data, y_true, y_pred_prob, threshold=0.5):
        self.data = data
        self.y_true = y_true
        self.y_pred = (y_pred_prob > threshold).astype(int)
        
    def check_demographic_parity(self, sensitive_col):
        """
        Compare approval rates (prediction = 0, i.e., Non-Default) across groups.
        Note: Model predicts 1 for Default. So Approval is 0.
        """
        df = pd.DataFrame({'group': self.data[sensitive_col], 'approved': 1 - self.y_pred})
        approval_rates = df.groupby('group')['approved'].mean()
        
        # AIR (Adverse Impact Ratio) = min_rate / max_rate
        min_rate = approval_rates.min()
        max_rate = approval_rates.max()
        air = min_rate / max_rate if max_rate > 0 else 0
        
        return {
            'rates': approval_rates.to_dict(),
            'air': air,
            'status': 'Fair' if air > 0.8 else 'Bias Detected' # 4/5ths rule
        }
        
    def check_equal_opportunity(self, sensitive_col):
        """
        Compare True Positive Rates (correct identification of defaulters) or 
        more commonly for credit: False Positive Rate (rejecting good customers).
        Let's look at TPR (True Default Rate) for this example.
        """
        # True Positive (Predicted Default | Actual Default)
        df = pd.DataFrame({
            'group': self.data[sensitive_col], 
            'y_true': self.y_true, 
            'y_pred': self.y_pred
        })
        
        # Filter for actual positives (defaulters)
        actual_defaulters = df[df['y_true'] == 1]
        tpr = actual_defaulters.groupby('group')['y_pred'].mean()
        
        return tpr.to_dict()

    def run_suite(self):
        report = {}
        # Check Sex (1=Male, 2=Female usually)
        if 'sex' in self.data.columns:
            report['sex_parity'] = self.check_demographic_parity('sex')
            
        # Check Education
        if 'education' in self.data.columns:
            report['edu_parity'] = self.check_demographic_parity('education')
            
        return report

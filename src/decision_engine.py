import pandas as pd
import numpy as np

class DecisionEngine:
    def __init__(self, model_manager, explainer):
        self.model = model_manager
        self.explainer = explainer
        
    def decide(self, features_df):
        """
        Full decision flow: Predict -> Band -> Rules -> Final Decision -> Explain
        """
        # 1. Prediction
        probs = self.model.predict_proba(features_df)
        
        results = []
        for i in range(len(features_df)):
            row = features_df.iloc[[i]]
            prob = probs[i]
            
            # 2. Risk Banding
            if prob < 0.2:
                band = 'Low Risk'
                initial_action = 'Approve'
            elif prob < 0.5:
                band = 'Medium Risk'
                initial_action = 'Manual Review'
            else:
                band = 'High Risk'
                initial_action = 'Reject'
                
            # 3. Business Rules (Overrides)
            policy_rule_hit = False
            final_action = initial_action
            rule_reason = None
            
            # Rule: Recent delinquency count > 3 -> Auto Reject
            if row['delinquency_count'].values[0] > 3:
                final_action = 'Reject'
                policy_rule_hit = True
                rule_reason = "Policy Override: Excessive recent delinquency"
                
            # Rule: Low age < 21 & High Ask (not available directly effectively, but illustrative)
            
            # 4. Reason Codes
            reasons = self.explainer.explain_local(row, top_k=3)
            if policy_rule_hit:
                reasons.insert(0, rule_reason)
                
            results.append({
                'id': row.get('id', i), # Assumption ID might be in index or col
                'probability': prob,
                'risk_band': band,
                'proposed_action': initial_action,
                'final_action': final_action,
                'reasons': reasons
            })
            
        return pd.DataFrame(results)

if __name__ == "__main__":
    # Test stub
    pass

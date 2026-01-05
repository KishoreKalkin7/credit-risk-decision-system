import shap
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

class Explainer:
    def __init__(self, model_path, data_sample):
        """
        Initialize explainer with model and a background dataset for SHAP.
        """
        with open(model_path, 'rb') as f:
            self.pipeline = pickle.load(f)
        
        self.model = self.pipeline.named_steps['classifier']
        self.preprocessor = self.pipeline.named_steps.get('scaler', None) # If scaler exists
        # If pipeline has imputer/scaler, we need to transform data before passing to SHAP if model is XGB
        # However, TreeExplainer works with raw data usually if we pipe it right, 
        # but better to provide transformed data if the model was trained on transformed data.
        
        # Transform sample
        if self.preprocessor:
             # This is tricky with Pipeline. We should access the transformation steps.
             # Easier to use the pipeline's transform method up to the classifier.
             self.transform_pipe = self.pipeline[:-1]
             self.data_sample_transformed = self.transform_pipe.transform(data_sample)
        else:
             self.data_sample_transformed = data_sample

        # Initialize SHAP explainer
        # For XGBoost, TreeExplainer is fast.
        try:
            self.explainer = shap.TreeExplainer(self.model)
        except:
            # Fallback for generic (e.g. Logistic Regression)
            self.explainer = shap.KernelExplainer(self.model.predict_proba, self.data_sample_transformed)

        self.feature_names = data_sample.columns.tolist()
        
        # Readable Feature Map
        self.feature_map = {
            'repayment_delay_max': 'Maximum historical repayment delay',
            'delinquency_count': 'Frequency of late payments',
            'utilization_avg': 'Average credit utilization',
            'utilization_max': 'Peak credit utilization',
            'balance_growth_6m': 'Growth in outstanding balance',
            'payment_ratio_avg': 'Payment-to-bill ratio',
            'pay_0': 'Most recent repayment status',
            'limit_bal': 'Credit Limit',
            'age': 'Customer Age'
        }

    def explain_global(self, X_val):
        """
        Generates global feature importance plot.
        """
        X_val_trans = self.transform_pipe.transform(X_val)
        shap_values = self.explainer.shap_values(X_val_trans)
        
        # Summary plot
        plt.figure()
        shap.summary_plot(shap_values, X_val_trans, feature_names=self.feature_names, show=False)
        plt.tight_layout()
        plt.savefig('dashboard/global_importance.png')
        plt.close()
        
        return shap_values

    def explain_local(self, row_data, top_k=3):
        """
        Generates reason codes for a single prediction.
        """
        # Transform
        row_trans = self.transform_pipe.transform(row_data)
        shap_values = self.explainer.shap_values(row_trans)
        
        # If classification, shap_values might be list [class0, class1]. We want class 1 (default).
        if isinstance(shap_values, list):
            sv = shap_values[1][0]
        else:
            sv = shap_values[0] # For XGB binary, it might return just one array, check dim.
            if len(sv.shape) > 1: # (1, features)
                sv = sv[0]
        
        # Get indices of top k positive contributors (pushing towards default)
        # We only care about reasons for HIGH risk usually, but prompt says "Explain every decision".
        # If risk is low, reasons might be "Good repayment history" (negative shap).
        # Let's return the most impactful features (absolute value) and their direction.
        
        indices = np.argsort(np.abs(sv))[::-1]
        reasons = []
        
        for i in indices[:top_k]:
            feature = self.feature_names[i]
            impact = sv[i]
            val = row_data.iloc[0][feature]
            
            human_name = self.feature_map.get(feature, feature)
            
            direction = "High" if impact > 0 else "Low" # Simplistic. 
            # Better: "Increases Risk" vs "Decreases Risk"
            effect = "increases risk" if impact > 0 else "decreases risk"
            
            # Formulate text
            # E.g. "Frequency of late payments (Value: 2) increases risk"
            reason = f"{human_name} ({val:.2f}) {effect}"
            reasons.append(reason)
            
        return reasons

if __name__ == "__main__":
    # Test explainability
    df_test = pd.read_csv('data/processed/test_set.csv')
    X_test = df_test.drop('default', axis=1)
    
    # Init explainer with a sample
    explainer = Explainer('models/best_model.pkl', X_test.iloc[:100])
    
    # Global
    print("Generating global explanation...")
    explainer.explain_global(X_test.iloc[:100])
    
    # Local
    print("\nLocal explanation for row 0:")
    reasons = explainer.explain_local(X_test.iloc[[0]])
    for r in reasons:
        print("-", r)

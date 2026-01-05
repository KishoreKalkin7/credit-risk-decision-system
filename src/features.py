import pandas as pd
import numpy as np

def create_behavioral_features(df):
    """
    Creates behavioral risk features from raw credit card data.
    """
    df_feat = df.copy()
    
    # 1. Repayment Behavior
    # PAY_0 to PAY_6 columns (PAY_1 is usually missing or PAY_0 is PAY_1)
    # Values: -2=no consumption, -1=paid in full, 0=use matching revolving credit, 1=delay 1 month, etc.
    pay_cols = ['pay_0', 'pay_2', 'pay_3', 'pay_4', 'pay_5', 'pay_6']
    
    # Max delay: max of the pay columns (considering only positive delays as risk)
    # We treat < 0 as 0 risk for delay calculation
    pay_pos = df_feat[pay_cols].clip(lower=0)
    df_feat['repayment_delay_max'] = pay_pos.max(axis=1)
    
    # Count of delinquent months (months with delay > 0)
    df_feat['delinquency_count'] = (df_feat[pay_cols] > 0).sum(axis=1)
    
    # 2. Credit Usage
    # Utilization = Bill Amount / Limit Balance
    # Calculate for each month and take average
    bill_cols = ['bill_amt1', 'bill_amt2', 'bill_amt3', 'bill_amt4', 'bill_amt5', 'bill_amt6']
    
    # Avoid division by zero (though limit_bal shouldn't be 0)
    limit = df_feat['limit_bal'].replace(0, 1) 
    
    util_cols = []
    for i, bill_col in enumerate(bill_cols):
        # Utilization can be negative (credit) or > 1 (over limit). We keep raw for now or clip?
        # Let's keep raw but creating features like 'avg_utilization'
        col_name = f'util_{i+1}'
        df_feat[col_name] = df_feat[bill_col] / limit
        util_cols.append(col_name)
        
    df_feat['utilization_avg'] = df_feat[util_cols].mean(axis=1)
    df_feat['utilization_max'] = df_feat[util_cols].max(axis=1)
    
    # Balance Growth: Trend. (Bill Amp 1 - Bill Amt 6) / Limit? Or just Bill 1 - Bill 6.
    # Positive means growing balance.
    df_feat['balance_growth_6m'] = (df_feat['bill_amt1'] - df_feat['bill_amt6']) / limit
    
    # 3. Repayment Capacity
    # Payment to Bill Ratio.
    # PAY_AMT1 is payment in Sept. BILL_AMT2 is bill in Aug. 
    # Logic: Did they pay off the previous bill?
    # Ratios: Pay1 / Bill2, Pay2 / Bill3 ... Pay5 / Bill6.
    # Pay6 has no previous bill in dataset (Bill7 unrelated/missing).
    
    pay_amt_cols = ['pay_amt1', 'pay_amt2', 'pay_amt3', 'pay_amt4', 'pay_amt5', 'pay_amt6']
    
    # We will compute straightforward ratios payment / current bill for simplicity 
    # or try to shift. Let's shift for better accuracy: Pay_amt1 vs Bill_amt2
    
    ratios = []
    for i in range(5): # 0 to 4
        pay_col = pay_amt_cols[i]     # e.g., pay_amt1
        bill_col = bill_cols[i+1]     # e.g., bill_amt2
        
        # safely divide
        # if bill is <= 0, ratio is tricky. 
        # If bill <=0 and we paid something, it's prepaid? 
        # Let's handle: if bill > 0 -> pay/bill. Else 1 (fully paid/no debt).
        
        ratio_col = f'pay_ratio_{i+1}'
        # Using numpy where for vectorized conditional logic
        # If Bill > 0, Ratio = Pay/Bill. Else 1.0 (assuming good standing if no bill)
        ratio = np.where(df_feat[bill_col] > 0, df_feat[pay_col] / df_feat[bill_col], 1.0)
        # Cap ratio at 1 (paid in full)? Or allow >1 (paid extra). Allow >1.
        
        df_feat[ratio_col] = ratio
        ratios.append(ratio_col)
        
    df_feat['payment_ratio_avg'] = df_feat[ratios].mean(axis=1)
    
    # Zero payment frequency: how many times pay_amt is 0?
    df_feat['zero_payment_count'] = (df_feat[pay_amt_cols] == 0).sum(axis=1)
    
    return df_feat

if __name__ == "__main__":
    from data_loader import load_data
    import os
    
    data_path = os.path.join("data", "raw", "default of credit card clients.xls")
    df = load_data(data_path)
    df_eng = create_behavioral_features(df)
    
    print("Features created successfully.")
    print("New columns:", [c for c in df_eng.columns if c not in df.columns])
    print(df_eng[['repayment_delay_max', 'utilization_avg', 'payment_ratio_avg']].head())

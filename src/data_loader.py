import pandas as pd
import os

def load_data(filepath):
    """
    Loads the credit card default dataset from an Excel file.
    Assumes header is at row 1 (0-indexed).
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    
    # improved reading: UCI dataset often has ID in the first column and headers in row 1
    try:
        df = pd.read_excel(filepath, header=1)
    except Exception as e:
        print(f"Error reading with header=1, trying default: {e}")
        df = pd.read_excel(filepath)
    
    # Clean column names
    df.columns = [c.lower().replace(' ', '_').replace('.', '') for c in df.columns]
    
    # Rename target column for clarity if it matches the usual 'default_payment_next_month'
    if 'default_payment_next_month' in df.columns:
        df.rename(columns={'default_payment_next_month': 'default'}, inplace=True)
    
    return df

if __name__ == "__main__":
    # Test loading
    data_path = os.path.join("data", "raw", "default of credit card clients.xls")
    try:
        df = load_data(data_path)
        print("Data loaded successfully!")
        print(f"Shape: {df.shape}")
        print("Columns:", df.columns.tolist())
    except Exception as e:
        print(f"Failed to load data: {e}")

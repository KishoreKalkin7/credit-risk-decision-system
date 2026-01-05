import numpy as np
import pandas as pd

def calculate_psi(expected, actual, buckets=10):
    """
    Calculate Population Stability Index (PSI) between two distributions.
    """
    # Define breakpoints
    breakpoints = np.arange(0, buckets + 1) / (buckets) * 100
    breakpoints = np.percentile(expected, breakpoints)
    
    # Calculate frequencies
    expected_percents = np.histogram(expected, breakpoints)[0] / len(expected)
    actual_percents = np.histogram(actual, breakpoints)[0] / len(actual)
    
    # Avoid zero division
    expected_percents = np.where(expected_percents == 0, 0.0001, expected_percents)
    actual_percents = np.where(actual_percents == 0, 0.0001, actual_percents)
    
    psi_value = np.sum((actual_percents - expected_percents) * np.log(actual_percents / expected_percents))
    
    return psi_value

class DriftMonitor:
    def __init__(self, reference_probs):
        self.reference = reference_probs
        
    def check_drift(self, new_probs):
        psi = calculate_psi(self.reference, new_probs)
        status = "Stable"
        if psi > 0.1:
            status = "Warning"
        if psi > 0.25:
            status = "Critical (Retrain Needed)"
            
        return {'psi': psi, 'status': status}

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pickle

st.set_page_config(page_title="Credit Risk Intelligence", layout="wide")

st.title("Credit Risk Decision System")

# Load Data
@st.cache_data
def load_results():
    if os.path.exists('data/processed/decisions_sample.csv'):
        decisions = pd.read_csv('data/processed/decisions_sample.csv')
        return decisions
    return None

decisions = load_results()

if decisions is not None:
    # Portfolio Overview
    st.header("Portfolio Overview")
    col1, col2, col3 = st.columns(3)
    
    total = len(decisions)
    approved = len(decisions[decisions['final_action'] == 'Approve'])
    rejected = len(decisions[decisions['final_action'] == 'Reject'])
    
    col1.metric("Total Cases Checked", total)
    col2.metric("Approval Rate", f"{approved/total:.1%}")
    col3.metric("Rejection Rate", f"{rejected/total:.1%}")
    
    # Risk Band Distribution
    st.subheader("Risk Band Distribution")
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(data=decisions, x='risk_band', order=['Low Risk', 'Medium Risk', 'High Risk'], palette='viridis')
    st.pyplot(fig)
    
    # Individual Explainer
    st.header("Customer Decision Explainer")
    cust_id = st.selectbox("Select Customer ID", decisions.index)
    
    row = decisions.loc[cust_id]
    
    c1, c2 = st.columns(2)
    c1.metric("Risk Band", row['risk_band'])
    c2.metric("Final Action", row['final_action'])
    
    if row['final_action'] == 'Reject':
         st.error(f"Action: REJECT ({row['risk_band']})")
    elif row['final_action'] == 'Approve':
         st.success(f"Action: APPROVE ({row['risk_band']})")
    else:
         st.warning(f"Action: MARKETING REVIEW ({row['risk_band']})")
         
    st.subheader("Reason Codes")
    reasons = eval(row['reasons']) # Convert string list back to list
    for r in reasons:
        st.write(f"- {r}")

else:
    st.error("No decision data found. Run the pipeline first.")
    
# Placeholder for Global Importance image
if os.path.exists('dashboard/global_importance.png'):
    st.header("Global Risk Drivers")
    st.image('dashboard/global_importance.png')

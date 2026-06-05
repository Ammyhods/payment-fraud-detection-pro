
import streamlit as st, pandas as pd, plotly.express as px
st.title("Fraud Detection Analytics Dashboard")
f=st.file_uploader("Upload creditcard.csv")
if f:
    df=pd.read_csv(f)
    st.metric("Transactions", len(df))
    st.metric("Frauds", int(df['Class'].sum()))
    st.plotly_chart(px.histogram(df,x='Class'))

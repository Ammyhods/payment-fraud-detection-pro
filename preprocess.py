
import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_data(path):
    df=pd.read_csv(path)
    scaler=StandardScaler()
    if 'Amount' in df.columns:
        df['AmountScaled']=scaler.fit_transform(df[['Amount']])
    return df

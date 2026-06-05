
def build_features(df):
    return df.drop(columns=['Class']), df['Class']

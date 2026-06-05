
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from src.preprocess import load_data
from src.features import build_features

df=load_data('data/creditcard.csv')
X,y=build_features(df)

Xtr,Xte,Ytr,Yte=train_test_split(X,y,test_size=0.2,stratify=y,random_state=42)

models={
 'logistic': LogisticRegression(max_iter=1000),
 'rf': RandomForestClassifier(n_estimators=200,random_state=42)
}

best=None; best_auc=0
for name,m in models.items():
    m.fit(Xtr,Ytr)
    auc=roc_auc_score(Yte,m.predict_proba(Xte)[:,1])
    print(name,auc)
    if auc>best_auc:
        best_auc=auc; best=m

joblib.dump(best,'best_model.pkl')
print('Saved model')

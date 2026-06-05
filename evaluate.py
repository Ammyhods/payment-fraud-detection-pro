
from sklearn.metrics import classification_report,confusion_matrix
def evaluate(model,X,y):
    pred=model.predict(X)
    print(confusion_matrix(y,pred))
    print(classification_report(y,pred))

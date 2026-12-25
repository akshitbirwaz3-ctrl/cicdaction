from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
import joblib
def train_model():
    iris=load_iris()
    x_train,x_test,y_train,y_test=train_test_split(iris.data,iris.target,test_size=0.2,stratify=iris.target,random_state=42)
    model=LogisticRegression(max_iter=200)
    model.fit(x_train,y_train)
    joblib.dump(model,"akshit.joblib")
    model=joblib.load("akshit.joblib")
    predict=model.predict(x_test)
    accuracy=accuracy_score(predict,y_test)
    print("accuracy: ",accuracy)
    return accuracy
if __name__== "__main__":
    train_model()


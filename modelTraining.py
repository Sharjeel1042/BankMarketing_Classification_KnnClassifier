import joblib
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.metrics import accuracy_score,precision_score,confusion_matrix
import math
import numpy as np
import joblib

df=pd.read_csv('bankCleaned.csv')

X=df.drop(columns=['y'])
y=df['y']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)


encoder=OneHotEncoder(sparse_output=False, handle_unknown="ignore")
scaler=MinMaxScaler()



#Dividing into numerical and categorical columns
numericalCols=['age','duration','pdays','previous','emp.var.rate','cons.price.idx','cons.conf.idx','euribor3m','nr.employed']
categoricalCols=['job','marital','education','default','housing','loan','contact','month','day_of_week','poutcome']

#Encoding data
X_train_encoded=encoder.fit_transform(X_train[categoricalCols])
X_test_encoded=encoder.transform(X_test[categoricalCols])

#Scaling data
X_train_scaled=scaler.fit_transform(X_train[numericalCols])
X_test_scaled=scaler.transform(X_test[numericalCols])


X_train_final=np.hstack([X_train_encoded,X_train_scaled])
X_test_final=np.hstack([X_test_encoded,X_test_scaled])

k=math.sqrt(df.shape[0])#202.95
print(k)
k=203
model=KNeighborsClassifier(n_neighbors=203)

model.fit(X_train_final,y_train)

y_pred=model.predict(X_test_final)


print('Accuracy Score: ',accuracy_score(y_test,y_pred))
print('Precision Score: ', precision_score(y_test,y_pred))
print('Confusion Matrix: \n', confusion_matrix(y_test,y_pred))


#Saving all architecture
joblib.dump(model,'model.joblib')
joblib.dump(scaler,'scaler.joblib')
joblib.dump(encoder,'encoder.joblib')
joblib.dump(numericalCols,'numericalColumns.joblib')
joblib.dump(categoricalCols,'categoricalColumns.joblib')
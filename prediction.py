import pandas as pd
import numpy as np
import joblib

def userInputPrediction(userInput):
    model=joblib.load('model.joblib')
    scaler=joblib.load('scaler.joblib')
    encoder=joblib.load('encoder.joblib')
    numCols=joblib.load('numericalColumns.joblib')
    catCols=joblib.load('categoricalColumns.joblib')

    user_df=pd.DataFrame([userInput])

    X_num=scaler.transform(user_df[numCols])
    X_cat=encoder.transform(user_df[catCols])

    X_all=np.hstack([X_cat,X_num])
    prediction=model.predict(X_all)[0]

    if prediction==1:
        return 'Yes, the consumer is more likely to purchase the subscription'
    else:
        return 'No, the user is less likely to purchase the subscription'




if __name__=="__main__":

    contactedBeforeInput=input('Enter: ')
    contactedBefore=-1
    if contactedBeforeInput.strip().lower()=='yes':
            contactedBefore=1
    else:
            contactedBefore=0


    user_input={
    'age':int(input('Age:')),
    'job':input('Job: '),
    'marital':input('Marital Status:'),
    'education':input('Education: '),
    'default':input('Credit in default: '),
    'housing':input('Housing Loan: '),
    'loan':input('Personal Loan: '),
    'contact':input('Contact method: '),
    'month':input('Month: '),
    'day_of_week':input('Day of the week: '),
    'duration':int(input('Call duration: ')),
    'campaign':int(input('Campaign: ')),
    'pdays':int(input('Days Passed: ')),
    'previous':int(input('Number of Contacts performed before: ')),
    'poutcome':input('Outcome of previous call: '),
    'emp.var.rate':float(input('Employment Variation rate: ')),
    'cons.price.idx':float(input('Consumer Price Index: ')),
    'cons.conf.idx':float(input('Consumer Confidence Index: ')),
    "euribor3m":float(input('Euribor 3 month rate: ')),
    'nr.employed':int(input('Number of Employees: ')),
    'contacted_before':contactedBefore
    }


    pred=userInputPrediction(user_input)
    print(pred)



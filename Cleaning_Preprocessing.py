import joblib
import pandas as pd
from joblib import dump,load


df = pd.read_csv('bank-additional-full.csv', sep=";")


#Creating a new column that tells if the person was contacted before or not
df['contacted_before']=df['pdays'].apply(lambda x: 0 if x==999 else 1)

#Replacing the value 999 with median of the column
median_pdays = df.loc[df['pdays'] != 999, 'pdays'].median()
df['pdays'] = df['pdays'].apply(lambda x: median_pdays if x == 999 else x)

#Converting target column(y) into binary
df['y']=df['y'].map({'yes':1,'no':0})

df.to_csv('bankCleaned.csv',index=False)
print(df.describe())

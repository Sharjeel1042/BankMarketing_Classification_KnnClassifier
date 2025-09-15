import streamlit as st
import joblib
from prediction import userInputPrediction

model = joblib.load('model.joblib')
st.title('Machine Learning Model to predict if the customer is going to subscribe to a service or not')

age = st.selectbox('Age', list(range(17, 101)))

job = st.selectbox('Job', ['Admin', 'Blue-collar', 'Entrepreneur', 'Housemaid', 'Management', 'Retired', 'Self-employed', 'Services', 'Student', 'Technician', 'Unemployed', 'Unknown'])

marital = st.selectbox('Marital Status', ['Divorced', 'Married', 'Single', 'Unknown'])

education = st.selectbox('Education', ['Basic.4y', 'Basic.6y', 'Basic.9y', 'Professional.course', 'University.degree', 'Illiterate', 'Unknown'])

default = st.selectbox('Default Credit', ['Yes', 'No', 'Unknown'])

housing = st.selectbox('Housing Loan', ['Yes', 'No', 'Unknown'])

loan = st.selectbox('Personal Loan', ['Yes', 'No', 'Unknown'])

contact = st.radio('Contact Method', ['Telephone', 'Cellular'])

month = st.selectbox('Last Contact Month of Year', ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])

day_of_week = st.selectbox('Last contact day of the week', ['Mon', 'Tue', 'Wed', 'Thu', 'Fri'])

duration = st.slider('Duration of the call(seconds)', 0, 5000, 500)

campaign = st.slider('Number of calls performed during this campaign for this client', 1, 60, 2)

pdays = st.slider('Number of days since last contact with this client', 0, 30, 1)

contactedBefore = st.radio('Was the client contacted before', ['Yes', 'No'])

previous = st.slider("Number of contacts performed during this campaign and for this client", 0, 10, 1)

poutcome = st.selectbox('Result of previous campaign call', ['Success', 'Failure', 'Nonexistent'])

emp_var_rate = st.slider('Employment Variance Rate', -5.0, 5.0, 0.0, step=0.1)

cons_price_idx = st.slider('Consumer Price Index', 90.0, 120.0, 95.0, step=0.1)

cons_conf_index = st.slider('Consumer Confidence Index', -75.0, 30.0, -40.0, step=0.5)

euribor3m = st.slider('Euribor 3 month rate', -1.0, 10.0, 1.0, step=0.1)

nr_employed = st.slider('Number of Employees', 4000.0, 6000.0, 5000.0, step=10.0)






user= {
    'age': age,
    'job': job.lower(),
    'marital': marital.lower(),
    'education': education.lower(),
    'default': default.lower(),
    'housing': housing.lower(),
    'loan': loan.lower(),
    'contact': contact.lower(),
    'month': month.lower(),
    'day_of_week': day_of_week.lower(),
    'duration': duration,
    'campaign': campaign,
    'pdays': pdays,
    'previous': previous,
    'poutcome': poutcome.lower(),
    'emp.var.rate': emp_var_rate,
    'cons.price.idx': cons_price_idx,
    'cons.conf.idx': cons_conf_index,
    'euribor3m': euribor3m,
    'nr.employed': nr_employed,
    'contacted_before': contactedBefore
}



if st.button("Predict likelihood"):
    pred = userInputPrediction(user)
    if pred == 1:
        st.success('High likelihood of subscribing')
    else:
        st.success('Low likelihood of subscribing')

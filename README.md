# Bank Marketing Subscription Prediction

## Overview
This project predicts whether a bank customer will subscribe to a term deposit using a machine learning model (K-Nearest Neighbors). The application features a user-friendly Streamlit frontend for inputting customer data and viewing predictions.

## Dataset
- **Source:** [Bank Marketing Dataset on Kaggle](https://www.kaggle.com/datasets/henriqueyamahata/bank-marketing)
- **Original Citation:**
  - S. Moro, P. Cortez and P. Rita. "A Data-Driven Approach to Predict the Success of Bank Telemarketing." Decision Support Systems, 2014. [doi:10.1016/j.dss.2014.03.001](http://dx.doi.org/10.1016/j.dss.2014.03.001)
- The dataset contains 41,188 records and 20+ features, including client, campaign, and economic indicators.

## Features
- **Frontend:** Streamlit app for user input
  - Categorical features: dropdowns/radio buttons
  - Numerical features: sliders (age via dropdown)
- **Backend:**
  - Data cleaning and feature engineering (`Cleaning_Preprocessing.py`)
  - Model training and evaluation (`modelTraining.py`)
  - Prediction logic (`prediction.py`)
- **Preprocessing:**
  - One-hot encoding for categorical features
  - MinMax scaling for numerical features
  - Feature engineering (e.g., replacing 999 in `pdays` with median, creating `contacted_before`)

## Setup Instructions
1. **Clone the repository**
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   (If `requirements.txt` is missing, install: `streamlit`, `scikit-learn`, `pandas`, `numpy`, `joblib`)
3. **Run preprocessing and model training (if not already done):**
   ```bash
   python Cleaning_Preprocessing.py
   python modelTraining.py
   ```
4. **Start the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

## Usage
- Input customer details using the provided UI controls.
- Click to get a prediction on whether the customer is likely to subscribe to the term deposit.

## Files
- `app.py`: Streamlit frontend
- `prediction.py`: Prediction logic
- `Cleaning_Preprocessing.py`: Data cleaning and feature engineering
- `modelTraining.py`: Model training and evaluation
- `.joblib` files: Saved model, encoder, scaler, and column lists
- `bank-additional-full.csv`: Raw dataset
- `bankCleaned.csv`: Cleaned dataset

## Example
1. Select values for all features in the UI
2. Click to predict
3. The app will display whether the customer is likely to subscribe

## License & Citation
- Please cite the original authors if you use this dataset or project in your research.

---
**Note:** This project is for educational purposes and demonstrates a complete ML workflow from data cleaning to deployment.


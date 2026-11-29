# Credit Wise – Loan Prediction System

A Machine Learning-based Loan Approval Prediction System built using Python and Streamlit.

## Project Overview

Credit Wise helps analyze applicant information and predict loan approval using three Machine Learning algorithms. It also provides an interactive dashboard for model comparison and dataset analytics.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- Seaborn
- Joblib

## Machine Learning Algorithms

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Gaussian Naive Bayes

## Features

- Interactive dashboard
- Loan approval prediction
- Multiple ML model selection
- Prediction confidence display
- Model performance comparison
- Dataset analytics and visualizations

## Model Performance

| Algorithm | Accuracy |
|---|---:|
| Logistic Regression | 88.0% |
| KNN | 78.5% |
| Gaussian Naive Bayes | 86.0% |

## How to Run

1. Clone this repository.
2. Install the required packages:

   `pip install -r requirements.txt`

3. Run the Streamlit application:

   `streamlit run app.py`

## Project Structure

```text
credit-wise-loan-prediction/
├── app.py
├── loan_approval_data.csv
├── Lone_model.ipynb
├── requirements.txt
├── README.md
└── models/
    └── credit_wise.pkl
```

## Disclaimer

This project is developed for educational purposes. Predictions are based on a trained machine learning model and should not be treated as actual financial approval decisions.
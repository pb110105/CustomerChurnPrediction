# Customer Churn Prediction and Retention Analysis

## Project Overview

This project analyzes telecommunications customer data and develops a
machine learning system to identify customers who are at risk of churn.

The project aims to answer two main questions:

1. Which customers are likely to leave the company?
2. Which factors are most strongly associated with customer churn?

## Dataset

The project uses the IBM Telco Customer Churn dataset.

The dataset contains customer demographic information, subscribed services,
contract information, payment methods, monthly charges, total charges and
customer churn status.

The raw dataset is not included in this repository. Place the downloaded CSV
file in:

```text
data/raw/

Current Progress
 Project setup
 Data understanding
 Missing-value inspection
 Duplicate inspection
 Target distribution analysis
 Data cleaning
 Exploratory data analysis
 Feature preprocessing
 Baseline model
 Model comparison
 Model explanation
 Streamlit deployment
Initial Findings
The dataset contains 7,043 customers and 33 columns.
There are no fully duplicated rows.
There are no duplicated customer IDs.
The customer churn rate is 26.54%.
Total Charges contains 11 blank values.
Total Charges is stored as an object instead of a numeric variable.
The target variable is moderately imbalanced.
Churn Label, Churn Score, and Churn Reason must not be used as model
features because they cause target leakage.

Project Structure
customer-churn-prediction/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   └── 01_data_understanding.ipynb
├── models/
├── reports/
│   └── figures/
├── src/
├── README.md
├── requirements.txt
└── .gitignore
Technologies
Python
Pandas
NumPy
Matplotlib
Seaborn
Scikit-learn
Jupyter Notebook
Target Variable

The project uses Churn Value as the target variable:

0: Customer did not churn
1: Customer churned

The initial class distribution is:

Churn Value	Customers	Percentage
0	5,174	73.46%
1	1,869	26.54%
Because of the class imbalance, model performance will not be evaluated using
accuracy alone. Precision, recall, F1-score, ROC-AUC, PR-AUC and the confusion
matrix will also be considered.
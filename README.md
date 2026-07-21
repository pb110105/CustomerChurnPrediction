# Customer Churn Prediction and Retention Analysis

## 1. Project Overview

This project analyzes telecommunications customer data and aims to develop a
machine learning model for predicting customers who are at risk of leaving the
company.

The project focuses on two main questions:

1. Which customers are likely to churn?
2. Which customer characteristics, services, contracts, and payment behaviors
   are associated with churn?

The final system is expected to support customer retention activities by
identifying high-risk customers and explaining the factors contributing to
their churn risk.

---

## 2. Business Problem

Customer churn occurs when a customer stops using a company's services.
For telecommunications companies, identifying customers who are likely to
leave can help the business:

- Detect high-risk customers earlier.
- Design appropriate retention campaigns.
- Understand the main causes of customer churn.
- Reduce customer acquisition costs.
- Improve customer lifetime value.
- Prioritize customers who require retention support.

This project treats churn prediction as a **binary classification problem**.

---

## 3. Dataset

The project uses the extended version of the **IBM Telco Customer Churn**
dataset.

The dataset contains information about:

- Customer demographics.
- Customer location.
- Subscribed telecommunications services.
- Contract type.
- Payment method.
- Monthly and total charges.
- Customer churn status.
- Customer lifetime value.
- Churn score and churn reason.

### Dataset dimensions

- Number of customers: **7,043**
- Number of columns: **33**
- Target variable: `Churn Value`

### Target definition

| Churn Value | Meaning |
|---:|---|
| 0 | Customer did not churn |
| 1 | Customer churned |

The raw dataset is not included in this repository. After downloading the
dataset, place the CSV file inside:

```text
data/raw/
```

---

## 4. Current Progress

## 4. Current Progress

- [x] Define the business problem
- [x] Create the project structure
- [x] Set up the Python environment
- [x] Load and inspect the dataset
- [x] Inspect column names and data types
- [x] Check missing and blank values
- [x] Check duplicated rows and customer IDs
- [x] Analyze the target distribution
- [x] Identify potential target leakage
- [x] Standardize column names
- [x] Convert `Total Charges` to a numeric variable
- [x] Handle missing values in `Total Charges`
- [x] Identify constant and unnecessary columns
- [x] Separate model features from leakage variables
- [x] Create the cleaned full dataset
- [x] Create the model-ready dataset
- [ ] Perform exploratory data analysis
- [ ] Build the preprocessing pipeline
- [ ] Split the training and testing data
- [ ] Train a baseline model
- [ ] Compare multiple machine learning models
- [ ] Tune model hyperparameters
- [ ] Evaluate the final model
- [ ] Explain model predictions
- [ ] Select a churn classification threshold
- [ ] Develop a Streamlit application
- [ ] Provide customer retention recommendations

## 5. Initial Data Understanding

### 5.1 Dataset size

The dataset contains:

```text
7,043 rows
33 columns
```

Each row represents one telecommunications customer.

### 5.2 Duplicate inspection

The dataset contains:

- **0 fully duplicated rows**
- **0 duplicated CustomerID values**
- **7,043 unique CustomerID values**

This indicates that each row represents a unique customer.

### 5.3 Missing and blank values

The `Total Charges` column contains:

- **11 blank values**
- Approximately **0.16%** of the dataset

Although `Total Charges` represents a numerical value, it is currently stored
as an `object` data type because of these blank values.

The issue will be handled during the data-cleaning stage.

The `Churn Reason` column contains values only for customers who have already
churned. Therefore, its missing values do not represent ordinary missing data.
Customers who have not churned do not have a churn reason.

### 5.4 Target distribution

The target variable has the following distribution:

| Churn Value | Customer count | Percentage |
|---:|---:|---:|
| 0 | 5,174 | 73.46% |
| 1 | 1,869 | 26.54% |

The number of non-churn customers is approximately 2.77 times the number of
churn customers.

This represents a moderate class imbalance.

A model that predicts every customer as non-churn would already achieve an
accuracy of 73.46%. Therefore, accuracy alone will not be sufficient for model
evaluation.

The project will also evaluate:

- Precision
- Recall
- F1-score
- Confusion matrix
- ROC-AUC
- PR-AUC

Recall for the churn class will be especially important because a false
negative means that a customer at risk of leaving was not detected.

---

## 6. Data Leakage Considerations

The following columns must not be used as model input features:

| Column | Reason |
|---|---|
| `Churn Label` | It directly represents the target variable |
| `Churn Score` | It is an existing churn-related score |
| `Churn Reason` | It is only known after the customer has churned |

Using these columns would cause **target leakage**, producing unrealistically
high model performance that would not be available in a real prediction
scenario.

The `CLTV` column will initially be excluded from the baseline model because it
is a calculated customer-value indicator. It may later be used for business
analysis, such as identifying customers with both high churn risk and high
lifetime value.

---

## 7. Initial Numerical Summary

Important continuous numerical variables include:

- `Tenure Months`
- `Monthly Charges`
- `Total Charges`

Initial observations:

- Average customer tenure is approximately **32.37 months**.
- Median customer tenure is **29 months**.
- Customer tenure ranges from **0 to 72 months**.
- Average monthly charge is approximately **64.76**.
- Monthly charges range from **18.25 to 118.75**.

Although `Senior Citizen` may be represented using categories or binary values,
it should be treated as a categorical variable rather than a continuous
numerical variable.

---

## 8. Planned Data-Cleaning Tasks

The next stage of the project will include:

1. Standardizing column names.
2. Converting `Total Charges` to a numerical data type.
3. Investigating the 11 blank `Total Charges` values.
4. Handling missing values using their business meaning.
5. Identifying and removing constant columns.
6. Separating model features from identifiers and leakage variables.
7. Creating a clean dataset for exploratory data analysis.
8. Creating a model-ready dataset for machine learning.

No customer records have been removed at the current stage.

---

## 9. Project Structure

```text
CustomerChurnPrediction/
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   └── 01_data_understanding.ipynb
│
├── models/
│
├── reports/
│   └── figures/
│
├── src/
│
├── .gitignore
├── README.md
└── requirements.txt
```

### Folder descriptions

| Folder | Purpose |
|---|---|
| `data/raw` | Original dataset |
| `data/processed` | Cleaned and transformed datasets |
| `notebooks` | Data analysis and model-development notebooks |
| `models` | Saved trained models |
| `reports/figures` | Charts and figures used in the report |
| `src` | Reusable Python source code |

---

## 10. Technologies

The project currently uses:

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Jupyter Notebook
- Git
- GitHub

Planned machine learning and deployment tools:

- Scikit-learn
- XGBoost
- SHAP
- Joblib
- Streamlit

---

## 11. Installation

Clone the repository:

```bash
git clone https://github.com/pb110105/CustomerChurnPrediction.git
```

Move into the project directory:

```bash
cd CustomerChurnPrediction
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

Place the dataset inside:

```text
data/raw/
```

Then open:

```text
notebooks/01_data_understanding.ipynb
```

---

## 12. Repository Status

The project has currently completed the **Data Understanding** stage.

The next development milestone is:

```text
Data Cleaning and Preparation
```

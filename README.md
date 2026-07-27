# Customer Churn Prediction and Retention Analysis

## 1. Project Overview

This project analyzes telecommunications customer data and develops a machine
learning system to identify customers who are at risk of leaving the company.

The project focuses on two main questions:

1. Which customers are likely to churn?
2. Which customer characteristics, services, contracts, and payment behaviors
   are associated with churn?

The final system is expected to support customer-retention activities by:

- Predicting customer churn risk.
- Identifying high-risk customer groups.
- Explaining the factors associated with churn.
- Supporting targeted retention strategies.
- Prioritizing valuable customers who require intervention.

Customer churn prediction is treated as a **binary classification problem**.

---

## 2. Business Problem

Customer churn occurs when a customer stops using a company's products or
services.

For telecommunications companies, customer churn may result in:

- Lost recurring revenue.
- Higher customer-acquisition costs.
- Lower customer lifetime value.
- Reduced customer loyalty.
- Increased competitive pressure.

Detecting customers who are likely to churn allows the company to take action
before they leave.

Possible retention actions include:

- Personalized offers.
- Contract renewal incentives.
- Technical-support improvements.
- Service-quality interventions.
- Pricing and package recommendations.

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
- Churn score.
- Churn reason.

### 3.1 Dataset dimensions

| Item | Value |
|---|---:|
| Number of customers | 7,043 |
| Number of original columns | 33 |
| Target variable | `Churn Value` |

Each row represents one unique telecommunications customer.

### 3.2 Target definition

The original target column is `Churn Value`.

| Churn Value | Meaning |
|---:|---|
| 0 | Customer did not churn |
| 1 | Customer churned |

After column-name standardization, the target is stored as:

```text
churn_value
```

### 3.3 Raw data

The raw dataset is not included in this repository.

After downloading the dataset, place the CSV file inside:

```text
data/raw/
```

---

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
- [x] Perform exploratory data analysis
- [x] Analyze churn by customer tenure
- [x] Analyze churn by contract and service characteristics
- [x] Analyze churn by payment behavior and charges
- [x] Analyze customer churn reasons
- [x] Split data into training and testing sets
- [x] Preserve the target distribution using stratified sampling
- [x] Define numerical and categorical features
- [x] Build the preprocessing pipeline
- [x] Standardize numerical variables
- [x] One-hot encode categorical variables
- [x] Validate preprocessing output
- [ ] Train a Dummy Classifier baseline
- [ ] Train a Logistic Regression baseline
- [ ] Evaluate the baseline models
- [ ] Compare multiple machine learning models
- [ ] Handle class imbalance if necessary
- [ ] Tune model hyperparameters
- [ ] Select the final model
- [ ] Explain model predictions
- [ ] Select a churn classification threshold
- [ ] Develop a Streamlit application
- [ ] Provide customer-retention recommendations

---

## 5. Initial Data Understanding

Data understanding was performed in:

```text
notebooks/01_data_understanding.ipynb
```

### 5.1 Dataset size

The original dataset contains:

```text
7,043 rows
33 columns
```

Each row represents one customer.

### 5.2 Duplicate inspection

The dataset contains:

- **0 fully duplicated rows**
- **0 duplicated CustomerID values**
- **7,043 unique CustomerID values**

Therefore, each customer ID appears only once in the dataset.

### 5.3 Missing and blank values

The `Total Charges` column initially contained:

- **11 blank values**
- Approximately **0.16%** of the dataset

Although `Total Charges` represents a numerical quantity, it was initially
stored as an `object` because of these blank values.

The `Churn Reason` column contains values only for customers who have already
churned.

Therefore, missing values in `Churn Reason` do not represent ordinary missing
data. Customers who have not churned naturally do not have a churn reason.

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
accuracy of 73.46%. Therefore, accuracy alone is not sufficient for evaluating
model performance.

The project will also use:

- Precision
- Recall
- F1-score
- Confusion matrix
- ROC-AUC
- PR-AUC

Recall for the churn class is particularly important because a false negative
means that a customer at risk of leaving was not detected.

### 5.5 Initial numerical summary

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

`Senior Citizen` is treated as a categorical variable because it represents
customer group membership rather than a continuous numerical measurement.

---

## 6. Data Cleaning and Preparation

Data cleaning was performed in:

```text
notebooks/02_data_cleaning.ipynb
```

### 6.1 Column-name standardization

Column names were converted to lowercase snake case for consistent use in
Python.

Examples:

| Original name | Standardized name |
|---|---|
| `CustomerID` | `customer_id` |
| `Senior Citizen` | `senior_citizen` |
| `Tenure Months` | `tenure_months` |
| `Monthly Charges` | `monthly_charges` |
| `Total Charges` | `total_charges` |
| `Churn Value` | `churn_value` |

### 6.2 Total Charges conversion

The `Total Charges` column was converted from:

```text
object
```

to:

```text
float64
```

All 11 customers with missing `total_charges` had:

```text
tenure_months = 0
```

These customers were newly registered and had not yet accumulated any total
charges.

Their missing `total_charges` values were therefore replaced with:

```text
0.0
```

No customer records were removed.

### 6.3 Constant columns

Columns containing only one value were identified because they provide no
useful information for distinguishing between customers.

These columns include:

- `count`
- `country`
- `state`

They are not included in the model feature set.

### 6.4 Model-ready dataset

The model-ready dataset contains:

| Item | Value |
|---|---:|
| Customers | 7,043 |
| Input features | 19 |
| Target variables | 1 |
| Total columns | 20 |
| Missing values | 0 |
| Removed customers | 0 |

Two processed datasets are generated:

| File | Purpose |
|---|---|
| `telco_churn_clean_full.csv` | Exploratory and business analysis |
| `telco_churn_model_ready.csv` | Preprocessing and model training |

---

## 7. Data Leakage Prevention

The following columns are excluded from the model input features:

| Column | Reason |
|---|---|
| `churn_label` | It directly represents the target variable |
| `churn_score` | It is an existing churn-related score |
| `churn_reason` | It is only known after the customer has churned |

Using these columns would cause **target leakage** and produce unrealistically
high model performance.

The `cltv` column is also excluded from the baseline model because it is a
calculated customer-value indicator.

However, `cltv` is retained in the full cleaned dataset for later business
analysis, such as identifying customers who have both:

- High predicted churn risk.
- High customer lifetime value.

---

## 8. Exploratory Data Analysis

Exploratory data analysis was performed in:

```text
notebooks/03_exploratory_data_analysis.ipynb
```

The analysis examines churn according to:

- Customer tenure.
- Monthly charges.
- Total charges.
- Contract type.
- Internet service.
- Technical support.
- Online security.
- Payment method.
- Paperless billing.
- Senior-citizen status.
- Partner status.
- Dependent status.

Additional analyses include:

- Churn rate by tenure group.
- Churn rate by contract type.
- Churn rate by tenure group and contract type.
- Churn rate by monthly-charge quartile.
- Common customer churn reasons.
- Customer lifetime value by churn status.

The `churn_reason` and `cltv` variables are used only for descriptive and
business analysis.

They are not included in the baseline model features.

The EDA results describe relationships observed in the dataset and do not
establish causal relationships.

---

## 9. Data Splitting and Preprocessing

Data splitting and preprocessing were implemented in:

```text
notebooks/04_preprocessing_and_split.ipynb
```

### 9.1 Feature and target separation

The model-ready dataset is divided into:

```text
X: 19 input features
y: churn_value
```

Their dimensions are:

```text
X: (7043, 19)
y: (7043,)
```

### 9.2 Numerical features

The three continuous numerical features are:

- `tenure_months`
- `monthly_charges`
- `total_charges`

These variables are standardized using:

```text
StandardScaler
```

After scaling the training data, the numerical variables have:

- Mean approximately equal to 0.
- Standard deviation approximately equal to 1.

Values displayed as `-0.0000` are effectively equal to zero and result from
floating-point precision.

### 9.3 Categorical features

The remaining sixteen model features are treated as categorical variables.

They are transformed using:

```text
OneHotEncoder
```

The encoder is configured with:

```python
handle_unknown="ignore"
```

This prevents prediction errors when future data contains a category that was
not present in the training set.

### 9.4 Train-test split

The dataset is divided into:

| Dataset | Customers | Percentage |
|---|---:|---:|
| Training set | 5,634 | 80% |
| Testing set | 1,409 | 20% |

The split uses:

```python
train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
```

Stratified sampling preserves the original churn distribution in both the
training and testing sets.

The full dataset, training set, and testing set therefore have churn rates
close to:

```text
26.54%
```

### 9.5 Leakage prevention during preprocessing

The preprocessing objects are fitted only on the training set:

```python
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)
```

The testing set is not used to calculate scaling parameters or determine
one-hot encoded categories.

This prevents information from the testing set from leaking into the training
process.

### 9.6 Planned model pipeline

During model training, preprocessing and classification will be combined in a
single Scikit-learn pipeline:

```python
Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", model)
])
```

The pipeline will receive the original feature data:

```python
model_pipeline.fit(X_train, y_train)
model_pipeline.predict(X_test)
```

The separately transformed variables `X_train_processed` and
`X_test_processed` were created only to validate the preprocessing stage.

They will not be passed into a pipeline that already contains the
preprocessor.

---

## 10. Model Evaluation Plan

The first modeling stage will compare:

1. Dummy Classifier
2. Logistic Regression

The Dummy Classifier will provide a simple reference baseline.

Logistic Regression will then be evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- ROC-AUC
- PR-AUC

The untouched testing set will be used for final baseline evaluation.

After the baseline stage, additional models may include:

- Decision Tree
- Random Forest
- XGBoost

Class-imbalance techniques such as class weights, oversampling, or SMOTE will
only be introduced if they improve the relevant evaluation metrics.

---

## 11. Project Structure

```text
CustomerChurnPrediction/
├── data/
│   ├── raw/
│   └── processed/
│       ├── telco_churn_clean_full.csv
│       └── telco_churn_model_ready.csv
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_exploratory_data_analysis.ipynb
│   └── 04_preprocessing_and_split.ipynb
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

### Notebook descriptions

| Notebook | Purpose |
|---|---|
| `01_data_understanding.ipynb` | Dataset structure and data-quality inspection |
| `02_data_cleaning.ipynb` | Data cleaning and model-feature preparation |
| `03_exploratory_data_analysis.ipynb` | Churn behavior and business analysis |
| `04_preprocessing_and_split.ipynb` | Stratified split and preprocessing pipeline |

### Folder descriptions

| Folder | Purpose |
|---|---|
| `data/raw` | Original dataset |
| `data/processed` | Cleaned and transformed datasets |
| `notebooks` | Data analysis and model-development notebooks |
| `models` | Saved preprocessing and trained models |
| `reports/figures` | Charts and figures generated during analysis |
| `src` | Reusable Python source code |

Generated processed datasets may not be included in GitHub if the
`data/processed` directory is ignored by Git.

They can be recreated by running the cleaning notebook.

---

## 12. Technologies

The project currently uses:

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook
- Git
- GitHub

Planned tools for later stages include:

- XGBoost
- SHAP
- Joblib
- Streamlit

---

## 13. Installation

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

Activate the virtual environment on Windows:

```bash
.venv\Scripts\activate
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

Place the raw dataset inside:

```text
data/raw/
```

Run the notebooks in the following order:

```text
01_data_understanding.ipynb
        ↓
02_data_cleaning.ipynb
        ↓
03_exploratory_data_analysis.ipynb
        ↓
04_preprocessing_and_split.ipynb
```

---

## 14. Repository Status

The project has completed the following stages:

```text
Project Setup
    ↓
Data Understanding
    ↓
Data Cleaning and Preparation
    ↓
Exploratory Data Analysis
    ↓
Train-Test Split and Preprocessing
```

The current model-ready dataset contains:

- 7,043 customers.
- 19 input features.
- One binary target variable.
- No missing values.
- No removed customers.

The dataset has been divided into training and testing sets using stratified
sampling.

Numerical features are standardized, and categorical features are one-hot
encoded through a reusable preprocessing pipeline.

The next development milestone is:

```text
Dummy Classifier and Logistic Regression Baseline
```

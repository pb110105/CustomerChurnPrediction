# Customer Churn Prediction and Retention Analysis

## Project Overview

This project develops an end-to-end machine learning system for predicting customer churn in a telecommunications company.

The project covers the complete data science workflow:

- Data understanding and quality inspection
- Data cleaning and leakage prevention
- Exploratory data analysis
- Feature preprocessing
- Baseline model comparison
- Class-imbalance handling
- Hyperparameter tuning
- Classification-threshold selection
- Final test evaluation
- SHAP-based model explainability
- Customer retention prioritization using churn risk and CLTV
- Interactive prediction through a Streamlit application

The final model is a tuned XGBoost classifier. It estimates the probability that a customer will churn and applies a fixed classification threshold of **0.35**.

---

## Business Problem

Customer churn occurs when a customer stops using a company's products or services.

For a telecommunications company, churn may lead to:

- Loss of recurring revenue
- Higher customer-acquisition costs
- Reduced customer lifetime value
- Lower customer loyalty
- Increased competitive pressure

The objective of this project is to identify customers who are likely to churn early enough for the company to take appropriate retention actions.

The final system supports three business tasks:

1. Predict customer churn probability.
2. Explain the main factors influencing each prediction.
3. Prioritize retention activities based on churn risk and customer lifetime value.

---

## Dataset

The project uses the extended **IBM Telco Customer Churn** dataset.

| Item | Value |
|---|---:|
| Customers | 7,043 |
| Original columns | 33 |
| Target variable | `Churn Value` |
| Non-churn customers | 5,174 |
| Churn customers | 1,869 |
| Churn rate | 26.54% |

Each row represents one unique telecommunications customer.

The dataset contains information about:

- Customer demographics
- Subscribed telecommunications services
- Contract type
- Payment method
- Monthly and total charges
- Customer tenure
- Churn status
- Customer lifetime value
- Churn score and churn reason

The original target column was standardized as:

```text
churn_value
```

where:

| Value | Meaning |
|---:|---|
| 0 | Customer did not churn |
| 1 | Customer churned |

---

## Data Cleaning

The main cleaning steps included:

- Standardizing column names to lowercase snake case
- Renaming `CustomerID` to `customer_id`
- Converting `Total Charges` from text to numeric
- Identifying 11 blank `total_charges` values
- Confirming that all 11 affected customers had zero months of tenure
- Replacing those blank values with `0.0`
- Confirming that the dataset contained no duplicate rows
- Confirming that all 7,043 customer IDs were unique
- Removing constant and non-informative columns from the model feature set
- Separating modeling variables from descriptive business variables

After cleaning, the model-ready dataset contained:

| Item | Value |
|---|---:|
| Customers | 7,043 |
| Input features | 19 |
| Target columns | 1 |
| Total columns | 20 |
| Missing values | 0 |
| Removed customers | 0 |

---

## Leakage Prevention

The following variables were excluded from model training:

| Variable | Reason |
|---|---|
| `churn_label` | Direct representation of the target |
| `churn_score` | Existing churn-related score |
| `churn_reason` | Available only after churn occurs |
| `cltv` | Retained for business prioritization rather than baseline prediction |

The `cltv` variable was preserved in the cleaned business dataset and later combined with predicted churn risk to prioritize retention actions.

---

## Exploratory Data Analysis

The exploratory analysis examined churn according to:

- Tenure
- Monthly charges
- Total charges
- Contract type
- Internet service
- Online security
- Technical support
- Payment method
- Paperless billing
- Senior-citizen status
- Partner status
- Dependent status
- Customer lifetime value
- Churn reasons

The analysis indicated that churn was more common among customers with characteristics such as:

- Short tenure
- Month-to-month contracts
- Higher monthly charges
- Fiber-optic internet service
- No online security
- No technical support
- Electronic-check payment

These patterns describe relationships observed in the dataset and should not be interpreted as proof of causality.

---

## Data Splitting and Preprocessing

The dataset was split using stratified sampling:

| Dataset | Customers | Percentage |
|---|---:|---:|
| Training set | 5,634 | 80% |
| Testing set | 1,409 | 20% |

The split used:

```python
train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
```

### Numerical features

The following numerical variables were standardized with `StandardScaler`:

- `tenure_months`
- `monthly_charges`
- `total_charges`

### Categorical features

The remaining 16 variables were encoded with `OneHotEncoder` using:

```python
handle_unknown="ignore"
```

Preprocessing and classification were combined in a single Scikit-learn pipeline to ensure that the same transformations were used during training and prediction.

---

## Model Development

The project compared the following classification algorithms:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

Model comparison was performed using stratified 5-fold cross-validation.

### Main cross-validation results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8119 | 0.6667 | 0.5819 | 0.6208 | 0.8590 | 0.6800 |
| XGBoost | 0.8064 | 0.6630 | 0.5518 | 0.6020 | 0.8588 | 0.6834 |

Logistic Regression achieved slightly better default-threshold classification metrics, while XGBoost achieved the strongest PR-AUC and provided greater flexibility for class weighting and threshold optimization.

After hyperparameter tuning and class-imbalance adjustment, the tuned XGBoost model was selected as the final model.

---

## Final Model

The final system uses:

```text
Model: Tuned XGBoost
Classification threshold: 0.35
```

The threshold was selected using out-of-fold predictions from the training data.

The selection rule required:

- Precision of at least 0.50
- Recall of at least 0.75
- Maximum F2-score
- F1-score and precision as secondary criteria

The test set was not used to select or modify the threshold.

---

## Final Test Results

The final model was fitted on the complete training set and evaluated once on the untouched test set.

| Metric | Result |
|---|---:|
| Accuracy | 0.7282 |
| Balanced accuracy | 0.7680 |
| Precision | 0.4930 |
| Recall | 0.8529 |
| Specificity | 0.6831 |
| F1-score | 0.6249 |
| F2-score | 0.7443 |
| ROC-AUC | 0.8566 |
| PR-AUC | 0.6720 |
| Alert rate | 45.92% |

### Confusion matrix

|  | Predicted non-churn | Predicted churn |
|---|---:|---:|
| Actual non-churn | 707 | 328 |
| Actual churn | 55 | 319 |

The selected threshold prioritizes recall. The model detected approximately **85.29%** of customers who actually churned, while accepting a larger number of false-positive alerts.

This trade-off is appropriate for a retention-screening system where missing a genuinely high-risk customer may be more costly than reviewing an additional customer.

---

## Model Explainability

SHAP was used to explain the final tuned XGBoost model.

The explanation stage used:

- 500 sampled test customers
- 46 transformed features
- TreeSHAP with `tree_path_dependent`
- Raw model output for SHAP contributions

The reconstructed probabilities differed from the model probabilities by a maximum of only:

```text
0.00000036
```

This confirmed that the SHAP values were consistent with the model predictions.

### Most influential original features

| Rank | Feature | Mean absolute SHAP |
|---:|---|---:|
| 1 | Contract | 0.8508 |
| 2 | Tenure Months | 0.5258 |
| 3 | Dependents | 0.5207 |
| 4 | Monthly Charges | 0.2438 |
| 5 | Online Security | 0.2183 |
| 6 | Internet Service | 0.2022 |
| 7 | Payment Method | 0.1886 |
| 8 | Tech Support | 0.1734 |
| 9 | Total Charges | 0.1238 |
| 10 | Paperless Billing | 0.1121 |

The model generally associated the following conditions with a higher churn prediction:

- Month-to-month contracts
- Short customer tenure
- No dependents
- Higher monthly charges
- No online security
- Fiber-optic internet
- Electronic-check payment
- No technical support

SHAP values explain the model's predictions. They do not prove that these variables directly cause churn.

---

## Customer Retention Prioritization

Predicted churn risk was combined with customer lifetime value.

The fixed churn threshold was:

```text
0.35
```

The median CLTV used to separate higher-value and lower-value customers was:

```text
4,527
```

| Priority group | Customers | Average churn probability | Average CLTV | Actual churn rate |
|---|---:|---:|---:|---:|
| Priority 1 – High risk and high value | 262 | 0.6358 | 5,304.71 | 48.09% |
| Priority 2 – High risk | 385 | 0.6687 | 3,284.49 | 50.13% |
| Priority 3 – High value, lower risk | 441 | 0.1021 | 5,414.72 | 6.80% |
| Priority 4 – Standard monitoring | 321 | 0.1165 | 3,539.96 | 7.79% |

Recommended business use:

- **Priority 1:** Immediate and personalized retention intervention
- **Priority 2:** Lower-cost or partially automated retention campaigns
- **Priority 3:** Proactive monitoring to protect long-term customer value
- **Priority 4:** Standard customer-care monitoring

---

## Streamlit Application

The project includes a Streamlit application that allows a user to:

- Enter customer information
- Generate a churn probability
- Apply the fixed threshold of 0.35
- Display the predicted churn class
- Display a customer risk level
- Show suggested retention or monitoring actions
- Review the feature values submitted to the model

The application loads the final saved pipeline from:

```text
models/final_churn_model.joblib
```

The model metadata is stored in:

```text
models/final_model_info.json
```

Run the application with:

```bash
python -m streamlit run app.py
```

---

## Project Structure

```text
CustomerChurnPrediction/
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── final_churn_model.joblib
│   └── final_model_info.json
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_exploratory_data_analysis.ipynb
│   ├── 04_preprocessing_and_split.ipynb
│   ├── 05_baseline_models.ipynb
│   ├── 06_model_comparison.ipynb
│   ├── 07_imbalance_and_hyperparameter_tuning.ipynb
│   ├── 08_threshold_selection.ipynb
│   ├── 09_final_test_evaluation.ipynb
│   └── 10_model_explainability.ipynb
│
└── reports/
    ├── figures/
    └── tables/
```

Generated processed datasets may be excluded from GitHub. They can be recreated by running the notebooks in sequence.

---

## Notebook Workflow

| Notebook | Purpose |
|---|---|
| `01_data_understanding.ipynb` | Dataset structure and data-quality inspection |
| `02_data_cleaning.ipynb` | Cleaning, leakage prevention, and model-ready data creation |
| `03_exploratory_data_analysis.ipynb` | Churn behavior and business analysis |
| `04_preprocessing_and_split.ipynb` | Stratified splitting and preprocessing pipeline |
| `05_baseline_models.ipynb` | Initial classification baselines |
| `06_model_comparison.ipynb` | Comparison of candidate algorithms |
| `07_imbalance_and_hyperparameter_tuning.ipynb` | Imbalance handling and model tuning |
| `08_threshold_selection.ipynb` | Out-of-fold threshold selection |
| `09_final_test_evaluation.ipynb` | Final evaluation on the untouched test set |
| `10_model_explainability.ipynb` | SHAP explanation and retention prioritization |

---

## Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- SHAP
- SciPy
- Joblib
- Streamlit
- Jupyter Notebook
- Git
- GitHub

---

## Installation

Clone the repository:

```bash
git clone https://github.com/pb110105/CustomerChurnPrediction.git
cd CustomerChurnPrediction
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
python -m streamlit run app.py
```

---

## Reproducing the Analysis

To reproduce the full project:

1. Place the raw IBM Telco Customer Churn CSV file inside `data/raw/`.
2. Install the packages listed in `requirements.txt`.
3. Run the notebooks in numerical order from `01` to `10`.
4. Confirm that the final model files are available in `models/`.
5. Run the Streamlit application.

The testing set should remain untouched until the final evaluation notebook.

---

## Business Recommendations

The model explanation and retention-priority analysis suggest the following possible actions:

- Encourage month-to-month customers to move to longer-term contracts
- Strengthen onboarding and early support for new customers
- Review service packages for customers with high monthly charges
- Offer technical-support or online-security trials
- Promote automatic payment methods
- Prioritize high-risk customers with high CLTV for personal intervention
- Use lower-cost automated campaigns for high-risk customers with lower CLTV

These recommendations are based on model associations and descriptive analysis. They should be validated through controlled business experiments before large-scale implementation.

---

## Limitations

- The project uses a historical public dataset rather than live company data.
- Model relationships should not be interpreted as causal effects.
- The classification threshold reflects a retention-oriented trade-off and may need adjustment for different business costs.
- The project does not currently include real-time data integration.
- Retention recommendations have not been validated through an A/B test.
- Model performance should be monitored if the customer population changes over time.

---

## Conclusion

This project delivers a complete customer-churn analysis and prediction workflow.

The final tuned XGBoost model achieved:

- Recall of **85.29%**
- ROC-AUC of **0.8566**
- PR-AUC of **0.6720**
- F2-score of **0.7443**

The system goes beyond binary prediction by adding SHAP explanations, CLTV-based retention prioritization, and a Streamlit interface.

The resulting workflow can support data-driven customer-retention planning while remaining transparent about model trade-offs and limitations.

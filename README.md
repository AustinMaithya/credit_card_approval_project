# Credit Card Approval Prediction Using Machine Learning

## Project Overview

This project develops a machine learning model to predict whether a customer is eligible for a credit card based on demographic, financial, and employment information.

The workflow covers the complete machine learning lifecycle including:

* Data loading and exploration
* Data cleaning and preprocessing
* Exploratory Data Analysis (EDA)
* Feature engineering
* Model training and evaluation
* Hyperparameter tuning
* Model serialization and deployment preparation

---

## Business Problem

Financial institutions receive numerous credit card applications daily. Manually evaluating every application can be time-consuming and prone to inconsistencies.

The goal of this project is to build a predictive machine learning model that can automatically determine whether an applicant is likely to be approved for a credit card based on historical customer data.

---

## Dataset Information

The project uses two datasets:

### Credit_card.csv

Contains applicant demographic and financial information.

### Credit_card_label.csv

Contains the target variable indicating credit card approval status.

### Features

| Feature         | Description                                   |
| --------------- | --------------------------------------------- |
| ind_id          | Customer ID                                   |
| gender          | Applicant gender                              |
| car_owner       | Car ownership status                          |
| property_owner  | Property ownership status                     |
| children        | Number of children                            |
| annual_income   | Annual income                                 |
| type_income     | Income category                               |
| education       | Education level                               |
| marital_status  | Marital status                                |
| housing_type    | Housing type                                  |
| birthday_count  | Age information                               |
| employed_days   | Employment duration                           |
| mobile_phone    | Mobile phone ownership                        |
| work_phone      | Work phone ownership                          |
| phone           | Phone ownership                               |
| email_id        | Email ownership                               |
| type_occupation | Occupation category                           |
| family_members  | Number of family members                      |
| label           | Credit card approval status (Target Variable) |

---

## Technologies Used

### Programming Language

* Python

### Libraries

#### Data Manipulation

* Pandas
* NumPy

#### Data Visualization

* Matplotlib
* Seaborn

#### Machine Learning

* Scikit-Learn
* XGBoost

#### Model Persistence

* Joblib

---

## Project Workflow

### 1. Data Loading

The datasets are loaded using Pandas:

```python
data = pd.read_csv("Credit_card.csv")
data_labels = pd.read_csv("Credit_card_label.csv")
```

---

### 2. Data Cleaning

The following preprocessing steps were performed:

#### Missing Value Treatment

* Missing values in `annual_income` were replaced using the mean income.

```python
data["annual_income"] = data["annual_income"].fillna(
    data["annual_income"].mean()
)
```

#### Handling Remaining Missing Values

```python
data = data.dropna()
```

#### Standardizing Categories

Gender values:

* M → Male
* F → Female

Car ownership:

* Y → Yes
* N → No

Property ownership:

* Y → Yes
* N → No

#### Data Corrections

Negative values in:

* birthday_count
* employed_days

were converted to positive values using:

```python
abs()
```

---

### 3. Exploratory Data Analysis (EDA)

Several visualizations were created to understand the dataset:

#### Income Distribution by Income Type

Bar Chart:

* Income Type vs Annual Income

#### Education Distribution

Pie Chart showing:

* Secondary Education
* Higher Education
* Academic Degree
* Incomplete Higher Education

---

### 4. Feature Engineering

Target variable was merged from:

```python
Credit_card_label.csv
```

and added to the main dataset as:

```python
label
```

The column:

```python
propert_owner
```

was renamed to:

```python
property_owner
```

---

### 5. Feature Selection

#### Numerical Features

```python
numeric_features = [
    "children",
    "annual_income",
    "birthday_count",
    "employed_days",
    "mobile_phone",
    "work_phone",
    "phone",
    "email_id",
    "family_members"
]
```

#### Categorical Features

```python
categorical_features = [
    "gender",
    "car_owner",
    "property_owner",
    "type_income",
    "education",
    "marital_status",
    "housing_type",
    "type_occupation"
]
```

---

### 6. Data Preprocessing Pipeline

A Scikit-Learn ColumnTransformer was used:

#### Numerical Data

* StandardScaler

#### Categorical Data

* OneHotEncoder

```python
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)
```

---

### 7. Machine Learning Models

The following classification algorithms were trained and evaluated:

#### Logistic Regression

```python
LogisticRegression()
```

#### Support Vector Classifier (SVC)

```python
SVC()
```

#### Decision Tree Classifier

```python
DecisionTreeClassifier()
```

#### Random Forest Classifier

```python
RandomForestClassifier()
```

#### XGBoost Classifier

```python
XGBClassifier()
```

---

### 8. Model Evaluation Metrics

Each model was evaluated using:

* Accuracy Score
* Precision Score
* Recall Score
* Confusion Matrix
* Classification Report

Example:

```python
accuracy_score(y_test, y_pred)
precision_score(y_test, y_pred)
recall_score(y_test, y_pred)
confusion_matrix(y_test, y_pred)
classification_report(y_test, y_pred)
```

---

### 9. Hyperparameter Tuning

The Random Forest model was optimized using GridSearchCV.

Parameter grid:

```python
RF_param_grid = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [5, 10, None],
    "model__min_samples_split": [2, 5, 10]
}
```

Cross-validation:

```python
cv = 5
```

Optimization metric:

```python
accuracy
```

Parallel processing:

```python
n_jobs = -1
```

---

### 10. Best Model Selection

GridSearchCV identifies:

* Best parameter combination
* Best cross-validation score

```python
grid_rf.best_params_
grid_rf.best_score_
```

The tuned Random Forest model was selected as the final production model.

---

## Model Saving

The trained model was saved using Joblib.

```python
import joblib

joblib.dump(
    grid_rf.best_estimator_,
    "credit_card_approval_model.pkl"
)
```

Saved model:

```text
credit_card_approval_model.pkl
```

---

## Project Structure

```text
credit-card-approval-project/
│
├── Credit_card.csv
├── Credit_card_label.csv
│
├── notebooks/
│   └── Credit_Card_Approval.ipynb
│
├── models/
│   └── credit_card_approval_model.pkl
│
├── README.md
│
└── requirements.txt
```

---

## How to Run the Project

### Clone Repository

```bash
git clone https://github.com/yourusername/credit_card-approval-project.git
```

### Navigate to Project Folder

```bash
cd credit-card-approval-project
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Jupyter Notebook

```bash
jupyter notebook
```

---

## Future Improvements

* Address class imbalance using SMOTE.
* Perform advanced feature engineering.
* Experiment with LightGBM and CatBoost.
* Deploy the model using Flask or FastAPI.
* Create an interactive dashboard using Streamlit.
* Monitor model performance in production.

---

## Results

The project successfully:

* Cleaned and prepared credit card application data.
* Built multiple classification models.
* Compared model performance using standard metrics.
* Tuned the best-performing Random Forest model.
* Saved the trained model for future deployment.

---

## Author

**AM**

Data Analyst | Data Scientist | Machine Learning Enthusiast

### Skills

* Python
* SQL
* Power BI
* Tableau
* Excel
* Machine Learning
* Data Visualization
* Predictive Analytics
* Model Deployment

---
#   c r e d i t _ c a r d _ a p p r o v a l _ p r o j e c t  
 
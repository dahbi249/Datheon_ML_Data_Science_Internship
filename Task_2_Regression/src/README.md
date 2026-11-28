# Task 2 — Housing Price Prediction (Regression)

## Overview

This project implements and evaluates regression models to predict median house values using the California Housing dataset.

The objective is to explore the dataset, perform data preprocessing and feature engineering, train multiple regression models, and compare their performance using appropriate evaluation metrics.

## Dataset

- **Name:** California Housing Dataset
- **Source:** [GitHub — California Housing CSV](https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv)
- **Number of records:** 20,640
- **Number of original features:** 10
- **Target variable:** `median_house_value`

The dataset contains geographical, demographic, and housing-related information, including median income, housing age, total rooms, population, and ocean proximity.

## Project Workflow

### 1. Data Exploration

- Inspected the dataset structure, dimensions, and data types.
- Analyzed missing values and duplicate records.
- Examined numerical feature distributions.
- Visualized the target variable distribution.
- Explored categorical feature frequencies.
- Analyzed correlations between numerical variables.

### 2. Data Preprocessing

- Handled missing values using median imputation for numerical features.
- Used the most frequent value to impute categorical missing values.
- Applied `StandardScaler` to numerical features.
- Applied `OneHotEncoder` to categorical features.
- Used a preprocessing pipeline with `ColumnTransformer`.

### 3. Feature Engineering

Created additional features to capture useful relationships:

- `rooms_per_household`
- `bedrooms_per_room`
- `population_per_household`
- `income_age_interaction`
- `income_rooms_interaction`

### 4. Model Training

Three regression models were implemented and evaluated:

- Ordinary Least Squares (OLS) Linear Regression
- Ridge Regression
- Lasso Regression

Ridge and Lasso hyperparameters were evaluated using cross-validation and `GridSearchCV`.

### 5. Model Evaluation

Models were evaluated using:

- **RMSE:** Root Mean Squared Error
- **MAE:** Mean Absolute Error
- **R² Score:** Coefficient of Determination

## Results

Final test-set performance after feature engineering:

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| OLS Linear Regression | 68,845.00 | 49,458.67 | 0.6383 |
| Ridge Regression | 68,853.90 | 49,464.23 | 0.6382 |
| Lasso Regression | 68,846.42 | 49,459.26 | 0.6383 |

**Best-performing model:** OLS Linear Regression, with an R² score of approximately 0.6383.

The three models achieved very similar results. This suggests that regularization provided little improvement over ordinary least squares for this particular feature set.

## Model Diagnostics

Predicted-versus-actual and residual plots were used to examine model behavior.

Key observations:

- The models tend to underestimate some higher-value houses.
- The target variable contains a noticeable ceiling at $500,001, which affects the prediction patterns.
- Residual plots indicate heteroscedasticity, meaning prediction errors do not have constant variance.
- Some nonlinear relationships may not be fully captured by the linear models.
- OLS can produce negative predictions, even though negative house prices are not meaningful.

These observations suggest that more advanced nonlinear models could potentially improve prediction performance.

## Project Structure

```text
Task_2_Regression/
│
├── notebooks/
│   └── regression_analysis.ipynb
│
├── src/
│
├── results/
│   ├── final_model_comparison.csv
│   ├── test_predictions.csv
│   ├── lasso_coefficients.csv
│   ├── OLS Predicted vs. Actual House Values.png
│   └── OLS Residuals vs. Predicted Values.png
│
└── README.md
```

*Adjust the filenames above if your actual notebook or result filenames differ.*

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Conclusion

This project demonstrates a complete regression workflow, from data exploration and preprocessing to feature engineering, model training, evaluation, and diagnostic analysis.

The three linear regression approaches achieved an R² score of approximately 0.64 on the test set. Although their performance was similar, the diagnostic analysis revealed limitations associated with linear modeling, including heteroscedasticity, nonlinear patterns, and the capped target values.

Further improvements could involve experimenting with nonlinear regression models such as Random Forest Regressor and XGBoost Regressor.
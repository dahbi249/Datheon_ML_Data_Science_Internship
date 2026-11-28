# Task 1 — Multi-Class Classification Benchmark

## Overview

This task implements an end-to-end multi-class classification pipeline using the **Iris dataset** and Scikit-learn.

The objective is to explore the dataset, preprocess the features, train and evaluate two classification models, and visualize their performance.

## Dataset

- **Dataset:** Iris
- **Source:** [Seaborn Iris CSV](https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv)
- **Original samples:** 150
- **Samples after duplicate removal:** 149
- **Features:** 4 numerical features
- **Target:** `species`
- **Classes:** Setosa, Versicolor, Virginica

One duplicate row was identified and removed during data cleaning. The cleaned dataset contains:

| Species | Samples |
|---|---:|
| Setosa | 50 |
| Versicolor | 50 |
| Virginica | 49 |
| **Total** | **149** |

No missing values were found.

## Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Workflow

1. Load the Iris dataset from the provided CSV source.
2. Perform exploratory data analysis (EDA).
3. Inspect missing values and duplicate rows.
4. Remove duplicate records.
5. Visualize feature relationships using a pairplot.
6. Separate features and target labels.
7. Split the dataset into training and testing sets using stratification.
8. Apply `StandardScaler` to the features for Logistic Regression.
9. Train and evaluate Logistic Regression and Decision Tree classifiers.
10. Compare model performance using classification metrics.
11. Visualize confusion matrices and decision boundaries.

## Data Preprocessing

The dataset was divided into:

- **Training set:** 80% — 119 samples
- **Testing set:** 20% — 30 samples

A stratified split was used to preserve class proportions.

`StandardScaler` was fitted on the training data and then applied to the training and testing data. This prevents information from the test set from influencing the scaling process.

Logistic Regression was trained using scaled features. Decision Tree was trained using the original numerical features because tree-based models do not require feature scaling.

## Models

### 1. Logistic Regression

A multi-class Logistic Regression model was trained using Scikit-learn.

### 2. Decision Tree Classifier

A Decision Tree classifier was trained using Scikit-learn.

Both models used a fixed random state for reproducibility.

## Evaluation Metrics

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

Macro-averaged precision, recall, and F1-score were used for model comparison.

## Results

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.9333 | 0.9333 | 0.9333 | 0.9333 |
| Decision Tree | 0.9333 | 0.9333 | 0.9333 | 0.9333 |

Both models correctly classified 28 out of 30 test samples.

The two models achieved the same evaluation scores on this test split.

## Visualizations

The project includes:

- **Pairplot:** Exploration of relationships between numerical features and species.
- **Confusion matrices:** Visualization of correct and incorrect predictions for each model.
- **Decision boundaries:** Two-dimensional visualization using Petal Length and Petal Width.

The decision boundary visualizations use two selected features for graphical interpretation. The benchmark models were trained using all four numerical features.

## Conclusion

Both Logistic Regression and Decision Tree achieved an accuracy of 93.33% on the test set.

The exploratory analysis showed that Petal Length and Petal Width are particularly useful for distinguishing Iris species. Setosa is clearly separated in these feature dimensions, while Versicolor and Virginica show some overlap.

This task demonstrates a complete classification workflow, from loading and cleaning data to training, evaluation, comparison, and visualization.

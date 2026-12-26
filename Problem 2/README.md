# Bank Marketing Term Deposit Prediction


## Problem statement

A banking institution wants to develop a model that predicts whether a customer will subscribe to a term deposit or not based on their banking behaviour. They have collected a dataset of past customers with information about their demographics, account details, and whether they subscribed to a term deposit or not. The bank wants to build a model using Logistic Regression to predict whether a new customer will subscribe to a term deposit or not based on their banking behaviour.

The dataset used for this problem statement is the "Bank Marketing Data Set" which contains information on customers of a bank. The dataset includes 17 attributes such as customer demographics, account details, and whether the customer subscribed to a term deposit or not. Each customer is classified as either yes or no based on whether they subscribed to a term deposit or not.


## 1. Project Objective

This project builds and evaluates binary classification models using **Logistic Regression** to predict whether a bank client will subscribe to a term deposit (`y: yes / no`) based on direct marketing campaign data (`bank-full.csv`).

Marketing campaigns operate under limited time and budget, so accurately identifying likely subscribers helps prioritize outreach. Because the dataset is heavily imbalanced (88.3% `no` vs. 11.7% `yes`), the project focuses on:

- Comparing standard versus class-balanced Logistic Regression models to see how weighting affects minority-class detection.
- Evaluating performance using imbalance-aware metrics (**F1-score**, **ROC-AUC**, and **PR-AUC**) alongside accuracy, since accuracy alone hides poor recall on the `yes` class.
- Measuring the real-world impact of the `duration` (call length) feature through an ablation experiment, because call duration is only known *after* a call ends and cannot be used for pre-call targeting.

## 2. Dataset and Data Preparation

- **Source File:** `Problem 2/Dataset/bank-full.csv`
- **Target Variable:** `y` (`yes` = client subscribed to a term deposit, `no` = did not subscribe).
- **Class Distribution:** 88.3% `no` / 11.7% `yes` (severe class imbalance).
- **Exploratory Data Analysis (EDA):** Visualized the target class distribution using a Seaborn `countplot` and inspected the mix of numerical and categorical features prior to modeling. This confirmed the severity of the imbalance and guided metric selection.
- **Train/Test Split:** Applied a stratified split via `train_test_split` so both training and test sets preserve the exact 88.3% / 11.7% minority-class ratio, preventing biased evaluation.

### Leakage-Free Preprocessing Pipeline

- Numerical features are scaled using `StandardScaler` so features sit on comparable scales, helping Logistic Regression converge properly.
- Categorical features are encoded using `OneHotEncoder` to convert text categories into binary columns without introducing artificial ordering.
- All preprocessing steps and the classifier are wrapped inside a scikit-learn `Pipeline`, ensuring transformers are fit strictly on training folds during cross-validation and never on the held-out test set.

## 3. Model Configurations

Three Logistic Regression configurations were trained and evaluated under the exact same preprocessing pipeline to keep comparisons fair:

1. **Standard Logistic Regression (All Features):** Uses default unweighted loss (`class_weight=None`) and trains on all input features, including `duration`. Serves as a baseline to show how a standard model behaves on imbalanced data.

2. **Balanced Logistic Regression (All Features):** Uses `class_weight="balanced"` to penalize misclassifications of the minority `yes` class more heavily, trained on all input features including `duration`. Designed to stop the model from defaulting to the majority `no` class.

3. **Balanced Logistic Regression (No `duration`):** Uses `class_weight="balanced"`, with the `duration` feature dropped prior to training. Simulates a realistic pre-call targeting scenario where call length is not yet known.

## 4. Experimental Results and Analysis

### 4.1 Test Set Performance Comparison

| Model Configuration        | Test Accuracy | F1-Score (yes) | ROC-AUC | PR-AUC |
| :------------------------- | :-----------: | :------------: | :-----: | :----: |
| Standard LR (All Features) |     0.9016    |     0.4533     |  0.9054 | 0.5445 |
| Balanced LR (All Features) |     0.8460    |     0.5528     |  0.9078 | 0.5375 |
| Balanced LR (No duration)  |     0.7554    |     0.3737     |  0.7721 | 0.4092 |

### 4.2 Key Findings

#### Standard vs. Balanced Class Weighting

- The Standard LR model achieves the highest accuracy (0.9016) simply by favoring the majority `no` class, which results in a lower F1-score (0.4533) on the minority `yes` class.
- Switching to Balanced LR (All Features) trades approximately 5.6 percentage points of accuracy (0.8460) for a substantial gain in minority-class detection: F1-score increases to 0.5528 (+0.0995) and ROC-AUC improves to 0.9078.
- On the test set, the balanced model achieves 0.81 recall and 0.42 precision on `yes`, capturing the vast majority of actual subscribers.
- Cross-validation and test metrics for the balanced model are closely aligned, indicating no overfitting.

#### Impact of the `duration` Feature (Data Leakage / Practicality)

- Removing `duration` causes a sharp drop across every metric:
  - Accuracy falls from 0.8460 to 0.7554.
  - F1-score drops from 0.5528 to 0.3737.
  - ROC-AUC drops from 0.9078 to 0.7721.
  - PR-AUC drops from 0.5375 to 0.4092.
- This confirms that call duration is by far the strongest predictive signal in the dataset.
- Because call length is only known after a call has occurred, the No `duration` model represents the true expected performance for pre-call lead targeting.

## 5. How to Run (Google Colab)

1. Open [Google Colab](https://colab.research.google.com/).
2. Upload the notebook (`Bank deposit prediction - Ajmain Rahman.ipynb`) via **File → Upload notebook**.
3. Upload `Problem 2/Dataset/bank-full.csv` to the Colab session storage using the **Files** panel on the left sidebar and verify the file path in the data-loading cell matches `/content/bank-full.csv`.
4. Run all cells sequentially via **Runtime → Run all**.
5. Inspect the EDA plots, cross-validation metrics, test set comparison table, and final test set evaluation plots.

**Note:** Required libraries (`pandas`, `numpy`, `matplotlib`, `seaborn`, and `scikit-learn`) are pre-installed in Google Colab.

## 6. Notes and Future Improvements

### Notebook Cleanup

- Update the final markdown heading from "Evaluation Plots (excluding the test dataset)" to "Test Set Evaluation Plots" to match the code.
- Pass `hue="y", legend=False` to `sns.countplot` to silence the Seaborn `FutureWarning`.

### Potential Improvements

- **Decision Threshold Tuning:** Optimizing the probability threshold on a validation split could improve precision/F1 trade-offs for specific marketing budget constraints.
- **Tree-Based Models:** Evaluating non-linear models such as Random Forest, Gradient Boosting, or XGBoost may improve pre-call performance without `duration`.

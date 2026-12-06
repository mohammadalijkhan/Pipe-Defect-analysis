# Defect Severity Classification: Quality Control

A machine learning project that tries to predict the **severity of manufacturing defects** (Minor, Moderate or Critical) from inspection records. The project compares three classifiers against a majority-class baseline using cross-validation, and tests statistically whether any feature carries information about severity.

> **Key finding:** No model beat the majority-class baseline, and no feature showed a significant relationship with severity. With the available data, defect severity **cannot be reliably predicted**. See [Results](#results).

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results](#results)
- [Conclusion](#conclusion)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Tech Stack](#tech-stack)
- [Limitations and Future Work](#limitations-and-future-work)
- [Author](#author)

---

## Project Overview

In quality control, knowing how severe a defect is helps teams prioritise repairs and allocate inspection effort. This project asks:

> *Can the severity of a defect be predicted from its type, location, inspection method, product, date and repair cost?*

To answer it, the notebook:

1. Explores the data and checks its quality.
2. Engineers features from the raw columns.
3. Tests each feature statistically against severity.
4. Trains and cross-validates three classifiers against a baseline.
5. Reports the results honestly, including the fact that the models do not beat guessing.

## Dataset

**File:** `defects_data.csv`: 1,000 defect records, 8 columns, with no missing values and no duplicate rows.

| Column | Type | Description |
|---|---|---|
| `defect_id` | int | Unique row identifier (dropped before modelling) |
| `product_id` | int | Product label, 1 to 100 (treated as categorical) |
| `defect_type` | categorical | Cosmetic, Functional, Structural |
| `defect_date` | date | Date the defect was recorded (Jan to Jun 2024) |
| `defect_location` | categorical | Component, Internal, Surface |
| `severity` | categorical | **Target:** Minor, Moderate, Critical |
| `inspection_method` | categorical | Automated Testing, Manual Testing, Visual Inspection |
| `repair_cost` | float | Repair cost, about 10 to 1,000 |

**Class distribution of the target:**

| Severity | Count | Share |
|---|---|---|
| Minor | 358 | 35.8% |
| Critical | 333 | 33.3% |
| Moderate | 309 | 30.9% |

The classes are fairly balanced, so random guessing gives roughly 33% accuracy and always predicting "Minor" gives 35.8%.

## Methodology

### 1. Exploratory Data Analysis
Class distribution, repair cost by severity (boxplot) and defect type vs severity.

### 2. Feature Engineering
- `defect_date` is converted to `month` and `day_of_week`. One-hot encoding raw dates would create about 180 noisy columns.
- `defect_id` is dropped because it is only a row number.
- `product_id` is treated as categorical because it is a label, not a quantity.

### 3. Statistical Testing
Each feature is tested against `severity`:
- **Chi-square test** for categorical features (and month / day of week).
- **Kruskal-Wallis test** for `repair_cost`.

### 4. Modelling
Three classifiers plus a baseline:

| Model | Notes |
|---|---|
| Baseline | `DummyClassifier(strategy='most_frequent')` |
| Random Forest | 100 trees |
| Gradient Boosting | Default `scikit-learn` settings |
| Logistic Regression | Multinomial, `max_iter=1000` |

Preprocessing (one-hot encoding for categorical features, standard scaling for numerical features) is wrapped in a `Pipeline` with a `ColumnTransformer`, so it is fitted only on training folds and **no information leaks from test data**.

### 5. Evaluation
**5-fold stratified cross-validation** is used instead of a single train/test split. With a 200-row test set, the margin of error is about ±3.4%, which is larger than the differences between the models. Cross-validated predictions are also used for the confusion matrix and classification report.

## Results

### Cross-validated accuracy

| Model | Mean accuracy | Std |
|---|---|---|
| **Baseline (most frequent)** | **0.358** | 0.002 |
| Random Forest | 0.321 | 0.043 |
| Gradient Boosting | 0.327 | 0.029 |
| Logistic Regression | 0.320 | 0.032 |

All three models score **below** the baseline.

### Feature vs severity tests

| Feature | Test | p-value | Significant (p < 0.05) |
|---|---|---|---|
| product_id | Chi-square | 0.969 | No |
| defect_type | Chi-square | 0.467 | No |
| defect_location | Chi-square | 0.753 | No |
| inspection_method | Chi-square | 0.434 | No |
| month | Chi-square | 0.898 | No |
| day_of_week | Chi-square | 0.136 | No |
| repair_cost | Kruskal-Wallis | 0.864 | No |

Mean repair cost is almost identical across severity levels: Critical 505.9, Minor 514.4, Moderate 501.6.

## Conclusion

- No model outperformed the majority-class baseline (about 35.8%) under 5-fold cross-validation.
- No feature has a statistically significant relationship with severity.
- **Defect severity cannot be reliably predicted from the available features.** The differences between models are within cross-validation noise, so none can be called "best".
- The dataset looks like it may be synthetic or randomly generated, which would explain the absence of signal.

This is a valid result: demonstrating with a baseline and statistical tests that a problem is not solvable with the given data is more useful than reporting a model that looks accurate by luck.

## Repository Structure

```
.
├── DAL-PR6-Quality_Control_updated.ipynb   # Main analysis notebook
├── defects_data.csv                        # Dataset (1,000 records)
├── requirements.txt                        # Python dependencies
└── README.md
```

## Getting Started

### Prerequisites
- Python 3.9 or newer
- Jupyter Notebook, JupyterLab or Google Colab

### Installation

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
pip install -r requirements.txt
```

### Run

```bash
jupyter notebook DAL-PR6-Quality_Control_updated.ipynb
```

Make sure `defects_data.csv` is in the same folder as the notebook. In Google Colab, upload the CSV to the session first.

### `requirements.txt`

```
pandas
numpy
scikit-learn
scipy
matplotlib
seaborn
jupyter
```

## Tech Stack

- **Language:** Python
- **Data handling:** pandas, NumPy
- **Machine learning:** scikit-learn (Random Forest, Gradient Boosting, Logistic Regression, Pipelines, cross-validation)
- **Statistics:** SciPy (chi-square, Kruskal-Wallis)
- **Visualisation:** Matplotlib, seaborn

## Limitations and Future Work

- The available features carry no detectable information about severity, so no model can do better than guessing.
- Collecting more informative features would be the most valuable next step, for example:
  - defect size or depth
  - material type
  - machine or process parameters
  - operator or shift
  - environmental conditions (temperature, humidity)
- Once such features exist, the same pipeline can be reused, and hyperparameter tuning and feature-importance analysis would then be worthwhile.
- With a larger dataset, the single-model comparison could be extended to other algorithms (e.g. XGBoost, SVM).

## Author

**Ali Khan**
BE Automation & Robotics, MES Wadia College of Engineering, Pune
Q-Batch, Roll No. 28

Feel free to open an issue or reach out with feedback.

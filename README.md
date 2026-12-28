# Cerebrovascular Accident Prognosis using Supervised Machine Learning Algorithms

> IEEE WCONF 2023 | Best Presentation Award | Copyright Office New Delhi, Reg. No. SW-16851/2023

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange.svg)](https://scikit-learn.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.6+-green.svg)](https://xgboost.readthedocs.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Overview

Compares Random Forest, XGBoost and a decision tree for stroke classification on a public clinical dataset, with a 2026 recheck on patients the models had never seen.

- **Paper:** [10.1109/WCONF58270.2023.10235122](https://doi.org/10.1109/WCONF58270.2023.10235122), IEEE WCONF 2023
- **Project page:** [niveditha-04.github.io/papers/cerebrovascular-accident-prognosis](https://niveditha-04.github.io/papers/cerebrovascular-accident-prognosis/)

## Authors

- **Bhalashri Sethuraman**, Assistant Professor, Department of Information Technology, Rajalakshmi Engineering College, Thandalam, India
- **Niveditha S**, Department of Biotechnology, Rajalakshmi Engineering College, Thandalam, India

## Dataset

[Public Kaggle stroke dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset), 5,110 records, 249 with a stroke.

The file is not included here. Download `healthcare-dataset-stroke-data.csv` and place it in the `data/` folder.

### Features

| Feature | Type | Description |
|---|---|---|
| `age` | Numerical | Age of the patient |
| `hypertension` | Binary | 0 = No, 1 = Yes |
| `heart_disease` | Binary | 0 = No, 1 = Yes |
| `ever_married` | Categorical | Yes / No |
| `work_type` | Categorical | Private, Self-employed, Govt, Children, Never worked |
| `Residence_type` | Categorical | Urban / Rural |
| `avg_glucose_level` | Numerical | Average glucose level in blood |
| `bmi` | Numerical | Body Mass Index |
| `smoking_status` | Categorical | Never smoked, Formerly smoked, Smokes, Unknown |
| `gender` | Categorical | Male / Female |
| `stroke` | Binary | **Target**, 1 = Stroke detected |

## Methodology

The paper uses clinical variables such as age, blood pressure, hypertension, heart disease, average glucose, BMI, smoking status and medical history.

![Clinical Classification](images/fig1_clinical_classification.png)

- **Models:** Random Forest, XGBoost and a decision tree
- **Data split:** training, validation and test sets
- **Tuning:** grid search and random search, assessed on the validation set
- **Metrics:** accuracy, sensitivity, specificity, precision and ROC AUC

![Proposed System Architecture](images/fig6_proposed_system_architecture.png)

![Training Testing Flowchart](images/fig8_training_testing_flowchart.png)

### Exploring the data

![Histogram Key Attributes](images/fig2_histogram_key_attributes.png)

![BMI Histogram and Boxplot](images/fig5_bmi_histogram_boxplot.png)

![Correlation Matrix](images/fig7_correlation_matrix.png)

### Model architectures

![Random Forest Architecture](images/fig3_random_forest_architecture.png)

![Decision Tree Architecture](images/fig4_decision_tree_architecture.png)

## Results (paper)

| Model | Test records | Wrong | Recall | Accuracy | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Random Forest | 1,945 | 11 | 100% | 99.43% | 100% |
| XGBoost | 1,945 | 40 | 100% | 97.94% | 99.84% |
| Decision Tree | 1,945 | 48 | 100% | 97.53% | 97.54% |

Accuracy is counted from each confusion matrix.

![Confusion Matrices](images/fig13_confusion_matrices.png)

![RF Confusion Report](images/fig9_rf_confusion_report.png)

![XGBoost Confusion Report](images/fig10_xgb_confusion_report.png)

![Decision Tree Confusion Report](images/fig11_dt_confusion_report.png)

![ROC Curves](images/fig12_roc_curves.png)

## 2026 recheck

Split first, balance only the training part, so each patient is tested once by a model that never saw them. This is a follow up and not part of the published paper.

| Model | Strokes found, of 249 | False positives, of 4,861 | Accuracy | ROC AUC |
|---|---:|---:|---:|---:|
| Random Forest | 10 | 53 | 94.3% | 0.795 |
| XGBoost | 41 | 182 | 92.4% | 0.796 |
| Decision Tree | 36 | 211 | 91.7% | 0.551 |
| Logistic regression | 195 | 1,266 | 74.2% | 0.836 |
| Always answering no stroke | 0 | 0 | 95.1% | 0.500 |

## Run the 2026 recheck

The recheck is one script, [recheck_2026/recheck_2026.py](recheck_2026/recheck_2026.py), kept apart from the notebook and the script of the published paper. Put the dataset in `data/` as described in [data/README.md](data/README.md), then run

```bash
pip install -r requirements.txt
python recheck_2026/recheck_2026.py
```

It prints the table above with the average precision (AP), and the strokes found and false positives of each model when its cutoff is set to find 80% of the strokes. Those cutoffs are chosen inside the training folds, so the test patients play no part in the choice. Add `--repeats 20` to also see the minimum and maximum across 20 repeats, which takes a few minutes. These are not confidence intervals. It ran with Python 3, scikit-learn 1.10.0, xgboost 3.5.0 and imbalanced-learn 0.14.2, and other versions can give slightly different counts.

## This repository

The notebook and script in this repository do the following.

- Fill missing BMI values with the median
- Encode the text columns with label encoding
- Balance the two groups with random oversampling
- Split the balanced data 80 to 20 and train the three models
- Also train KNN and logistic regression
- Run a 20 fold cross validation on scaled data balanced with SMOTE

```bash
pip install -r requirements.txt
python src/cva_prognosis.py
```

## License

MIT, see [LICENSE](LICENSE).

# ML-FINALProject2026-HIGGS-ELHAMHEDAYAT
"Higgs Boson Particle Classification Project Using Machine Learning"
# HIGGS Particle Classification with Machine Learning

## Executive Summary

This repository contains the code and documentation for a machine learning project focused on classifying particle physics events using the **HIGGS dataset**. The primary objective is to distinguish between signal events (Higgs bosons production) and background noise processes. This is accomplished by applying a comprehensive data science pipeline, including data preprocessing, feature selection, and a robust model evaluation strategy using **Nested Cross-Validation**.

## Problem Description

The study of the Higgs boson is crucial in modern particle physics to understand the origin of mass. However, detecting Higgs boson production in particle colliders is challenging due to the overwhelming background noise. This project treats this as a binary classification problem: identifying "Signal" (Higgs production) versus "Background" (other known processes).

## Dataset

* **Source:** UCI Machine Learning Repository
* **Samples:** 100,000 (sampled from the original dataset for computational efficiency)
* **Total Features:** 28 (including kinematic properties and higher-level functions)
* **Target:** Binary Class (Signal / Background)

## Project Pipeline

The project is structured into three main phases:

### Phase 1: Data Preprocessing

1.  **Outlier Analysis (IQR Method):** Identified and managed outliers using the Interquartile Range (IQR) method. To prevent data loss, outliers were capped at the lower ($Q1 - 1.5 \times IQR$) and upper ($Q3 + 1.5 \times IQR$) bounds rather than removed. This approach is critical for the stability of distance-based models.
2.  **Feature Scaling (MinMaxScaler):** Normalised all features to the $[0, 1]$ range to ensure equal representation in gradyan-based and distance-based models.

### Phase 2: Feature Selection (ANOVA F-score)

To reduce model complexity and computational cost while mitigating the risk of overfitting, a filter-based **ANOVA F-score** feature selection method was applied. The top **15** most significant features were selected for model training, reducing the feature space from 28 to 15 while preserving critical information.

### Phase 3: Modeling and Evaluation (Nested Cross-Validation)

A rigorous **Nested Cross-Validation** strategy (Flowchart B) was employed to ensure unbiased model performance estimates and avoid data leakage.

* **Outer Loop:** 5-Fold Cross-Validation for overall performance estimation.
* **Inner Loop:** 3-Fold Cross-Validation for hyperparameter tuning using **GridSearchCV**.

#### Tested Models:

1.  **k-Nearest Neighbors (KNN)**
2.  **XGBoost** (Gradient Boosting Decision Trees)
3.  **Multilayer Perceptron (MLP)** (Artificial Neural Network)

> **Note:** Support Vector Machines (SVM) was excluded from the analysis due to its extreme $O(N^3)$ computational complexity, which was prohibitive for the 100,000 sample size.

## Model Performance Results

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | Training Time (min) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | **0.7151** | **0.7299** | 0.7313 | **0.7306** | **0.7916** | **1.22** |
| **MLP** | 0.7139 | 0.7177 | **0.7576** | 0.7366 | 0.7897 | 59.50 |
| **KNN** | 0.6648 | 0.6681 | 0.7266 | 0.6961 | 0.7197 | 12.75 |

## Findings and Interpretation

* **XGBoost: The Superior Model.** XGBoost achieved the highest overall performance with an **Accuracy of 71.51%** and **ROC-AUC of 0.7916**. Crucially, it trained in just **1.22 minutes**, approximately **49 times faster** than MLP, demonstrating a massive computational advantage. The selected features aligned perfectly with XGBoost's tree-based structure.
* **MLP: Strong but Costly.** The MLP model showed competitive performance (**ROC-AUC = 0.7897**) and achieved the highest Recall (**0.7576**), indicating it was best at not missing positive events. However, its training time of nearly an hour is a significant practical drawback.
* **KNN: Limitations of Distance-Based Approach.** KNN underperformed (**Accuracy = 66.48%**), confirming that the complex, non-linear particle interactions in the HIGGS dataset cannot be effectively modeled by a simple Euclidean distance approach.

The project successfully demonstrated that the **IQR Capping + MinMaxScaler + ANOVA Feature Selection + Nested CV** combination establishes a reliable machine learning pipeline for complex particle physics data.

## License

This project is licensed under the MIT License - see the `LICENSE` file for details.

## References

1.  UCI Machine Learning Repository. (2014). HIGGS Dataset.

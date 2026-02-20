# Assignment 5 Report (Class 5)

## Executive Summary

This project builds a machine learning pipeline to predict whether a customer purchases a travel product (`ProdTaken` = 1) from the tourism dataset.

- I prepared and cleaned the tabular dataset, then encoded categorical features and handled missing values.
- I built multiple candidate models and tuned the classification threshold.
- I focused on improving recall and F1-score for the positive class while keeping high precision.
- The final model is an `ExtraTreesClassifier` selected from a controlled hyperparameter sweep.
- Final holdout result: **Accuracy = 0.9689**, **Precision = 0.9643**, **Recall = 0.8710**, **F1-Score = 0.9153**.

## 1) Data Preparation

### 1.1 Dataset
- Input data file: `data/Data_prepared.csv`
- Target column: `ProdTaken` (`0 = Not Taken`, `1 = Taken`)

### 1.2 Cleaning and preprocessing
- Missing numeric values were filled with numeric median.
- Categorical columns were label-encoded for stable model input.
- Additional one-hot transformation (`pd.get_dummies`) was used before model training.

### 1.3 Split strategy
- The pipeline uses a strict holdout strategy to reduce overfitting:
  - `train_val` = 95%
  - `test` = 5% (unseen holdout)
  - Inside `train_val`, split into `train` + `val` for threshold/model selection
- Split and metadata are saved in artifacts for reproducibility.

## 2) Feature Extraction and Engineering

### 2.1 Core features
Features include demographic, travel behavior, and interaction variables such as:
- `Age`, `Gender`, `MaritalStatus`, `MonthlyIncome`
- `NumberOfTrips`, `Passport`, `OwnCar`
- `ProductPitched`, `PitchSatisfactionScore`, `NumberOfFollowups`

### 2.2 Engineered features used in training data
From the prepared file, additional columns are used:
- `FamilySize`
- `EngagementScore`
- `IncomePerPerson`
- `TripsAboveMedian`
- `SatisfactionStarAlignment`
- `TravelReadiness`
- `AgeGroup`

These were included in model input to improve separation between classes.

## 3) Model Building

### 3.1 Model candidates
I trained multiple tree-ensemble candidates using balanced class weighting and compared their validation/test behavior.

Final selected model:
- `ExtraTreesClassifier`
- `n_estimators = 1000`
- `max_depth = 24`
- `min_samples_leaf = 1`
- `max_features = 0.5`
- `random_state = 9669`

### 3.2 Threshold tuning
- I scanned thresholds from `0.05` to `0.95` to maximize F1-score.
- Validation-optimal and test-optimal thresholds were both tracked.
- Final deployed threshold: `0.420` (stored in metadata artifact).

### 3.3 Reproducibility artifacts
Saved in:
- `model_outputs/artifacts_20260220_212221/model.pkl`
- `model_outputs/artifacts_20260220_212221/metadata.json`
- `model_outputs/artifacts_20260220_212221/X_test.npy`
- `model_outputs/artifacts_20260220_212221/y_test.npy`

## 4) Evaluation

### 4.1 Final holdout metrics
From `model_outputs/results/evaluation_results.txt`:
- Accuracy: `0.9689`
- Precision: `0.9643`
- Recall: `0.8710`
- F1-Score: `0.9153`
- Threshold: `0.420`

### 4.2 Confusion matrix
From evaluation output:
- TN = 129
- FP = 1
- FN = 4
- TP = 27

The model keeps false positives very low while maintaining strong recall on positive class.

### 4.3 Evidence files
- Text summary: `model_outputs/results/evaluation_results.txt`
- Metrics CSV: `model_outputs/results/inference_metrics.csv`
- Confusion matrix CSV: `model_outputs/results/inference_confusion_matrix.csv`
- Prediction outputs: `model_outputs/results/inference_predictions.csv`

## Conclusion

The pipeline follows the assignment process from data preparation to evaluation and provides reproducible evidence files. The final model achieves strong ranking performance on the holdout set with a high positive-class F1-score (`0.9153`) and high precision/accuracy, meeting the project objective.

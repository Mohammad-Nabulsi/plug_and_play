# Plug-and-Play Tabular ML Utilities

This repository contains reusable scripts for Kaggle-style tabular regression and classification workflows. It works with datasets like Ames Housing and Iris, and it keeps preprocessing, training, tuning, inference, evaluation, and EDA as separate steps.

## Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`tensorflow` and `xgboost` are included for the full toolkit. If you only need scikit-learn models, you can skip those two packages.

## Main Scripts

### EDA

```powershell
python scripts/eda.py --dataset examples/mock_ames_10.csv --target SalePrice --output-dir outputs/eda
```

Creates `summary.json`, `describe.csv`, `missing_rates.csv`, `correlations.csv`, and target distribution files.

### Preprocess

```powershell
python scripts/preprocess.py --dataset examples/mock_ames_10.csv --target SalePrice --output-path outputs/processed_ames.csv --categorical-strategy onehot --scale standard
```

Supported categorical strategies: `onehot`, `ordinal`, `passthrough`.
Supported scaling: `standard`, `minmax`, `none`.

### Train

Regression example with random forest:

```powershell
python scripts/train.py --dataset examples/mock_ames_10.csv --target SalePrice --task regression --model random_forest --output-dir outputs/rf --model-params "{`"n_estimators`": 50, `"random_state`": 42}"
```

You can also avoid shell escaping with either `--model-params n_estimators=50,random_state=42` or `--model-params @examples/rf_params.json`.

Iris-style classification example with logistic regression:

```powershell
python scripts/train.py --dataset iris.csv --target species --task classification --model logistic_regression --output-dir outputs/logreg --model-params "{`"C`": 1.0, `"max_iter`": 1000}"
```

Supported model names include:

- `logistic_regression`
- `svm`
- `random_forest`
- `gradient_boosting`
- `xgboost`
- `ann_sklearn`
- `linear_regression`
- `ridge`

For TensorFlow/Keras:

```powershell
python scripts/train_keras_ann.py --dataset examples/mock_ames_10.csv --target SalePrice --task regression --output-dir outputs/keras_ann --epochs 50
```

### Hyperparameter Tuning

```powershell
python scripts/tune.py --dataset examples/mock_ames_10.csv --target SalePrice --task regression --model random_forest --output-dir outputs/tuned_rf --cv 2 --scoring neg_root_mean_squared_error --param-grid @examples/rf_grid.json
```

The tuning script uses `GridSearchCV` on a train split and then scores the best model on a validation split. There is no test split because competition datasets usually provide separate test data.

### Inference

```powershell
python scripts/infer.py --model-path outputs/rf/model.joblib --dataset examples/mock_ames_10.csv --output-path outputs/rf/predictions.csv --id-column Id
```

### Evaluate Stored Predictions

```powershell
python scripts/evaluate.py --predictions outputs/rf/validation_predictions.csv --target SalePrice --task regression --output-json outputs/rf/eval.json
```

Classification metrics: accuracy, macro precision, macro recall, macro F1, weighted F1.
Regression metrics: MAE, MSE, RMSE, R2, mean target.

## Notes for Kaggle

- Keep `Id` in inference outputs when submissions require it.
- Use `onehot` for linear models and SVMs unless categorical cardinality is too high.
- Tree models usually work well with `ordinal` or `onehot`; try both with validation.
- Scale numerical columns for logistic regression, SVM, and ANN models.
- Use validation metrics that match the competition metric. For Ames-style regression, `neg_root_mean_squared_error` or log-transforming `SalePrice` are common next steps.
# plug_and_play

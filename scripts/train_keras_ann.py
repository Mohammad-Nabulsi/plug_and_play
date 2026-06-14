"""Train a Keras ANN on preprocessed tabular data.

This optional script requires tensorflow. It is separate from scripts/train.py
because TensorFlow is heavier than the core scikit-learn workflow.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

sys.path.append(str(Path(__file__).resolve().parents[1]))
from ml_utils.data import load_table
from ml_utils.keras_ann import build_keras_ann
from ml_utils.preprocessing import build_preprocessor


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a TensorFlow/Keras dense ANN for tabular data.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--task", choices=["classification", "regression"], required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=15)
    args = parser.parse_args()

    import tensorflow as tf

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    df = load_table(args.dataset)
    X = df.drop(columns=[args.target])
    y = df[args.target]
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=args.val_size, random_state=42)

    preprocessor = build_preprocessor(X_train, categorical_strategy="onehot", scale="standard")
    X_train_arr = preprocessor.fit_transform(X_train).astype("float32")
    X_val_arr = preprocessor.transform(X_val).astype("float32")
    joblib.dump(preprocessor, output / "preprocessor.joblib")

    label_encoder = None
    if args.task == "classification":
        label_encoder = LabelEncoder()
        y_train_arr = label_encoder.fit_transform(y_train)
        y_val_arr = label_encoder.transform(y_val)
        joblib.dump(label_encoder, output / "label_encoder.joblib")
        n_classes = len(label_encoder.classes_)
    else:
        y_train_arr = np.asarray(y_train, dtype="float32")
        y_val_arr = np.asarray(y_val, dtype="float32")
        n_classes = None

    model = build_keras_ann(input_dim=X_train_arr.shape[1], task=args.task, n_classes=n_classes)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=max(3, args.patience // 3)),
    ]
    model.fit(X_train_arr, y_train_arr, validation_data=(X_val_arr, y_val_arr), epochs=args.epochs, batch_size=args.batch_size, callbacks=callbacks)
    model.save(output / "keras_model.keras")


if __name__ == "__main__":
    main()


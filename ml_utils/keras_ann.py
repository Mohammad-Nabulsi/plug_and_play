"""Optional Keras ANN builder for users who install TensorFlow.

This module is intentionally separate so the rest of the toolkit works without
TensorFlow. Use the sklearn MLP model for quick CPU-only smoke tests.
"""

from __future__ import annotations


def build_keras_ann(input_dim: int, task: str, n_classes: int | None = None, hidden=(256, 128, 64), dropout=0.2, learning_rate=1e-3):
    """Create a strong default dense ANN for tabular data.

    Classification uses softmax for multiclass and sigmoid for binary targets.
    Regression uses a linear output with mean squared error.
    """
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise ImportError("Install tensorflow to use build_keras_ann.") from exc

    model = tf.keras.Sequential()
    model.add(tf.keras.layers.Input(shape=(input_dim,)))
    for units in hidden:
        model.add(tf.keras.layers.Dense(units, activation="relu"))
        model.add(tf.keras.layers.BatchNormalization())
        model.add(tf.keras.layers.Dropout(dropout))

    if task == "classification":
        if n_classes is None:
            raise ValueError("n_classes is required for classification.")
        if n_classes == 2:
            model.add(tf.keras.layers.Dense(1, activation="sigmoid"))
            loss = "binary_crossentropy"
            metrics = ["accuracy"]
        else:
            model.add(tf.keras.layers.Dense(n_classes, activation="softmax"))
            loss = "sparse_categorical_crossentropy"
            metrics = ["accuracy"]
    elif task == "regression":
        model.add(tf.keras.layers.Dense(1))
        loss = "mse"
        metrics = [tf.keras.metrics.RootMeanSquaredError(name="rmse")]
    else:
        raise ValueError("task must be classification or regression")

    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate), loss=loss, metrics=metrics)
    return model


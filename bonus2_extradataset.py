"""
bonus2_extradataset.py
======================
BONUS MARK 2: Extra Dataset
Evaluates the primary Deep Learning architecture (EfficientNetB0)
on a completely different dataset (CIFAR-10) to verify generalization.
"""

import time
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras import layers, Model, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical

from config import FIGURES_DIR, RANDOM_SEED
from evaluation import compute_metrics, plot_confusion_matrix, save_results

tf.random.set_seed(RANDOM_SEED)

# CIFAR-10 Classes
CIFAR_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

def load_cifar10():
    print("[INFO] Downloading/Loading CIFAR-10 dataset...")
    (X_train, y_train), (X_test, y_test) = cifar10.load_data()
    
    # EfficientNet expects float32 in [-1, 1] range (handled by preprocess_input)
    X_train = preprocess_input(X_train.astype("float32"))
    X_test  = preprocess_input(X_test.astype("float32"))
    
    y_train = to_categorical(y_train, 10)
    y_test  = to_categorical(y_test, 10)
    
    return X_train, y_train, X_test, y_test

def build_efficientnet_cifar():
    # CIFAR-10 is 32x32
    backbone = EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(32, 32, 3),
        pooling=None,
    )
    backbone.trainable = False

    inputs = Input(shape=(32, 32, 3))
    x = backbone(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(10, activation="softmax")(x)

    model = Model(inputs, outputs, name="EfficientNetB0_CIFAR10")
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

def run_bonus2_cifar():
    print("======================================================")
    print("  [BONUS 2] Extra Dataset: CIFAR-10")
    print("======================================================")
    
    t0 = time.time()
    
    X_train, y_train, X_test, y_test = load_cifar10()
    model = build_efficientnet_cifar()
    
    print("\n[INFO] Training EfficientNetB0 on CIFAR-10 (Head Only, max 10 epochs)...")
    from tensorflow.keras.callbacks import EarlyStopping
    es = EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True)
    
    model.fit(
        X_train, y_train,
        batch_size=128,
        epochs=10,
        validation_split=0.1,
        callbacks=[es],
        verbose=1
    )
    
    total_time = time.time() - t0
    print(f"\n[BONUS 2] CIFAR-10 Training time: {total_time:.1f}s")
    
    print("\n[INFO] Evaluating EfficientNetB0 on CIFAR-10 test set...")
    y_pred_prob = model.predict(X_test, verbose=1)
    y_pred = np.argmax(y_pred_prob, axis=1)
    y_true = np.argmax(y_test, axis=1)
    
    metrics = compute_metrics(y_true, y_pred, CIFAR_CLASSES, "Bonus 2 (CIFAR-10)")
    
    plot_confusion_matrix(
        y_true, y_pred, CIFAR_CLASSES,
        title="Bonus 2: EfficientNetB0 (CIFAR-10)",
        fname="cm_bonus2_cifar10.png"
    )
    
    results = {**metrics, "training_time": total_time}
    save_results(results, "bonus2_cifar10_results.json")
    print("\n[SUCCESS] Bonus 2 (Extra Dataset) Complete!")

if __name__ == "__main__":
    run_bonus2_cifar()

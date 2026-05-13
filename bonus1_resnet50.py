"""
bonus1_resnet50.py
==================
BONUS MARK 1: Extra CNN Model
Applies an additional CNN architecture (ResNet50) using the same dataset
(Brain Tumor MRI) to compare against the primary model.
"""

import os
import time
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras import layers, Model, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from config import (
    TRAIN_DIR, TEST_DIR, MODEL_DIR, FIGURES_DIR,
    NUM_CLASSES, CLASS_NAMES, IMG_HEIGHT, IMG_WIDTH, RANDOM_SEED,
    AUGMENTATION, DL_CONFIG
)
from evaluation import compute_metrics, plot_confusion_matrix, save_results

tf.random.set_seed(RANDOM_SEED)

def build_resnet50_model():
    backbone = ResNet50(
        include_top=False,
        weights="imagenet",
        input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
        pooling=None,
    )
    # Freeze backbone
    backbone.trainable = False

    inputs = Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3))
    x = backbone(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    model = Model(inputs, outputs, name="ResNet50_BrainTumor")
    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

def run_bonus1_resnet():
    print("======================================================")
    print("  [BONUS 1] Extra CNN Model: ResNet50")
    print("======================================================")
    
    t0 = time.time()
    
    # Use ImageDataGenerator to load from disk to avoid memory limits and use correct preprocessing
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        validation_split=0.20,
        **AUGMENTATION
    )
    test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

    train_generator = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=32,
        class_mode='categorical',
        subset='training',
        seed=RANDOM_SEED
    )
    
    val_generator = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=32,
        class_mode='categorical',
        subset='validation',
        seed=RANDOM_SEED
    )

    test_generator = test_datagen.flow_from_directory(
        TEST_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=32,
        class_mode='categorical',
        shuffle=False
    )

    model = build_resnet50_model()
    
    print("\n[INFO] Training ResNet50 (Head Only, max 10 epochs)...")
    from tensorflow.keras.callbacks import EarlyStopping
    es = EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True)
    
    model.fit(
        train_generator,
        epochs=10,
        validation_data=val_generator,
        callbacks=[es],
        verbose=1
    )
    
    total_time = time.time() - t0
    print(f"\n[BONUS 1] ResNet50 Training time: {total_time:.1f}s")
    
    print("\n[INFO] Evaluating ResNet50 on test set...")
    y_pred_prob = model.predict(test_generator, verbose=1)
    y_pred = np.argmax(y_pred_prob, axis=1)
    y_true = test_generator.classes
    
    metrics = compute_metrics(y_true, y_pred, CLASS_NAMES, "Bonus 1 (ResNet50)")
    
    plot_confusion_matrix(
        y_true, y_pred, CLASS_NAMES,
        title="Bonus 1: ResNet50 (Brain Tumor)",
        fname="cm_bonus1_resnet.png"
    )
    
    results = {**metrics, "training_time": total_time}
    save_results(results, "bonus1_resnet_results.json")
    print("\n[SUCCESS] Bonus 1 (Extra CNN) Complete!")

if __name__ == "__main__":
    run_bonus1_resnet()

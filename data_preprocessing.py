"""
data_preprocessing.py
=====================
Handles image loading from the data directory, resizing, normalization,
and splitting into Training, Validation, and Testing sets.
"""

import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from config import TRAIN_DIR, TEST_DIR, IMG_HEIGHT, IMG_WIDTH, CLASS_NAMES, VAL_SPLIT, RANDOM_SEED, AUGMENTATION

def _load_images_from_directory(directory_path):
    """Internal helper to load images and labels from a given directory."""
    X = []
    y = []
    
    if not os.path.exists(directory_path):
        print(f"[WARNING] Directory not found: {directory_path}")
        print("          Please run download_dataset.py first!")
        return np.array([]), np.array([])

    for label_idx, class_name in enumerate(CLASS_NAMES):
        class_dir = os.path.join(directory_path, class_name)
        if not os.path.exists(class_dir):
            continue
            
        print(f"[INFO] Loading {class_name} from {directory_path}...")
        for img_name in os.listdir(class_dir):
            img_path = os.path.join(class_dir, img_name)
            img = cv2.imread(img_path)
            if img is not None:
                # Convert BGR to RGB
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                # Resize to target dims (224x224)
                img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_LINEAR)
                X.append(img)
                y.append(label_idx)
                
    # Convert to numpy arrays and apply EfficientNet preprocessing (float32 normalization)
    X = np.array(X, dtype="float32")
    X = preprocess_input(X)
    y = np.array(y, dtype="int32")
    return X, y

def load_and_split_data():
    """
    Loads all training and testing data into memory.
    Splits the Training directory into Train and Validation sets.
    Returns: X_train, X_val, X_test, y_train, y_val, y_test
    """
    print("======================================================")
    print("  Loading Dataset Into Memory")
    print("======================================================")
    
    X_train_full, y_train_full = _load_images_from_directory(TRAIN_DIR)
    X_test, y_test = _load_images_from_directory(TEST_DIR)
    
    if len(X_train_full) == 0:
        return None, None, None, None, None, None

    # Perform stratified split on the training folder to carve out a validation set
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full,
        test_size=VAL_SPLIT,
        stratify=y_train_full,
        random_state=RANDOM_SEED
    )
    
    print("\n[INFO] Data Shapes:")
    print(f"       X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"       X_val:   {X_val.shape}, y_val:   {y_val.shape}")
    print(f"       X_test:  {X_test.shape}, y_test:  {y_test.shape}")
    
    return X_train, X_val, X_test, y_train, y_val, y_test

def build_augmented_generators(X_train, y_train, X_val, y_val, batch_size):
    """
    Returns Keras ImageDataGenerators for the End-to-End approach.
    Training generator applies augmentations. Validation generator does not.
    """
    # Training Generator with augmentation
    train_datagen = ImageDataGenerator(**AUGMENTATION)
    
    # Validation Generator (no augmentation)
    val_datagen = ImageDataGenerator()
    
    train_flow = train_datagen.flow(X_train, y_train, batch_size=batch_size, seed=RANDOM_SEED)
    val_flow = val_datagen.flow(X_val, y_val, batch_size=batch_size, seed=RANDOM_SEED)
    
    return train_flow, val_flow

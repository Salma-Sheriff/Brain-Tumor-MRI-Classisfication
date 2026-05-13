"""
approach1_svm.py
================
Approach-1: DL-Based Feature Learning + ML Classifier

Architecture
------------
  1. EfficientNet-B0 (ImageNet weights, frozen) as feature extractor.
  2. StandardScaler to zero-mean and unit-variance the features.
  3. Linear Support Vector Machine (LinearSVC).
"""

import time
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler

from config import SVM_CONFIG, CLASS_NAMES, EXTRACTION_BATCH_SIZE
from evaluation import compute_metrics, plot_confusion_matrix, save_results

def extract_features(model, X, batch_size):
    """Pass images through the frozen backbone to extract feature vectors."""
    return model.predict(X, batch_size=batch_size, verbose=1)

def run_approach1(X_train, X_val, X_test, y_train, y_val, y_test):
    """
    Executes Approach-1 end-to-end.
    Returns the results dictionary.
    """
    print("\n======================================================")
    print("  [Approach-1] DL Features + SVM")
    print("======================================================")
    
    t0 = time.time()
    
    # 1. Load Pre-trained Backbone (frozen)
    print("[INFO] Loading frozen EfficientNet-B0 backbone...")
    backbone = EfficientNetB0(
        include_top=False,
        weights="imagenet",
        pooling="avg"  # GlobalAveragePooling2D
    )
    
    # Combine Train and Val since SVM doesn't need a separate validation set
    X_train_full = np.concatenate([X_train, X_val], axis=0)
    y_train_full = np.concatenate([y_train, y_val], axis=0)
    
    # 2. Extract Features
    print("[INFO] Extracting features for Train+Val set...")
    features_train = extract_features(backbone, X_train_full, EXTRACTION_BATCH_SIZE)
    
    print("[INFO] Extracting features for Test set...")
    features_test = extract_features(backbone, X_test, EXTRACTION_BATCH_SIZE)
    
    # 3. Scale Features
    print("[INFO] Scaling features (StandardScaler)...")
    scaler = StandardScaler()
    features_train_scaled = scaler.fit_transform(features_train)
    features_test_scaled = scaler.transform(features_test)
    
    # 4. Train SVM
    print(f"[INFO] Training LinearSVC (C={SVM_CONFIG['C']})...")
    svm_clf = LinearSVC(
        C=SVM_CONFIG["C"],
        max_iter=SVM_CONFIG["max_iter"],
        random_state=SVM_CONFIG["random_state"]
    )
    svm_clf.fit(features_train_scaled, y_train_full)
    
    total_time = time.time() - t0
    print(f"\n[Approach-1] Total training time: {total_time:.1f}s")
    
    # 5. Evaluate
    print("[Approach-1] Evaluating on test set...")
    y_pred = svm_clf.predict(features_test_scaled)
    
    metrics = compute_metrics(y_test, y_pred, CLASS_NAMES, "Approach-1 (DL Features + SVM)")
    
    plot_confusion_matrix(
        y_test, y_pred, CLASS_NAMES,
        title="Approach-1: EfficientNet-B0 Features + Linear SVM",
        fname="cm_approach1_svm.png"
    )
    
    results = {**metrics, "training_time": total_time, "y_pred": y_pred.tolist()}
    save_results({k: v for k, v in results.items() if k != "y_pred"}, "approach1_svm_results.json")
    
    return results

if __name__ == "__main__":
    from data_preprocessing import load_and_split_data
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_data()
    if X_train is not None:
        run_approach1(X_train, X_val, X_test, y_train, y_val, y_test)

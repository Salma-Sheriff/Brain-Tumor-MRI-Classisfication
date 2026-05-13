"""
main.py
=======
Main driver script for the Brain Tumor MRI classification project.
This script compares Approach-1 (DL Features + SVM) with
Approach-2 (End-to-End DL).
"""

import os
import sys

from config import TRAIN_DIR
from download_dataset import download_and_setup_dataset
from data_preprocessing import load_and_split_data
from approach1_svm import run_approach1
from approach2_endtoend import run_approach2
from evaluation import plot_comparison_bar, plot_training_time_comparison, print_final_summary

def main():
    print("======================================================")
    print("  Brain Tumor MRI -- DL vs SVM Comparison Project")
    print("  CAI3105 / CS460")
    print("======================================================")
    
    # Check if dataset exists, if not, download it
    if not os.path.exists(TRAIN_DIR):
        print("\n[INFO] Dataset not found in 'data/' directory.")
        download_and_setup_dataset()
        
    # 1. Load Data
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_data()
    
    if X_train is None:
        print("[ERROR] Failed to load data. Exiting.")
        sys.exit(1)
        
    # 2. Run Approach 1 (DL Features + SVM)
    results_a1 = run_approach1(X_train, X_val, X_test, y_train, y_val, y_test)
    
    # 3. Run Approach 2 (End-to-End Deep Learning)
    results_a2 = run_approach2(X_train, X_val, X_test, y_train, y_val, y_test)
    
    # 4. Generate Comparative Visualizations
    print("\n[INFO] Generating comparative visualizations...")
    plot_comparison_bar(results_a1, results_a2)
    plot_training_time_comparison(results_a1["training_time"], results_a2["training_time"])
    
    # 5. Print Final Summary Table
    print_final_summary(results_a1, results_a2)

if __name__ == "__main__":
    main()

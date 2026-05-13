"""
download_dataset.py
===================
Downloads the masoudnickparvar/brain-tumor-mri-dataset using kagglehub
and moves it to the project's data directory.
"""

import os
import shutil
import kagglehub
from config import DATA_DIR

def download_and_setup_dataset():
    print("[INFO] Attempting to download dataset via kagglehub...")
    print("       If this is your first time, you may be prompted for your Kaggle username and API key.")
    
    # Download latest version
    path = kagglehub.dataset_download("masoudnickparvar/brain-tumor-mri-dataset")
    print(f"[INFO] Dataset downloaded to: {path}")
    
    # Kagglehub caches the dataset. Let's copy it to the local config.DATA_DIR
    print(f"[INFO] Copying dataset to project directory: {DATA_DIR} ...")
    
    # The dataset zip usually contains 'Training' and 'Testing' folders.
    # We will copy all contents of the downloaded path into DATA_DIR.
    for item in os.listdir(path):
        source = os.path.join(path, item)
        destination = os.path.join(DATA_DIR, item)
        
        if os.path.isdir(source):
            if not os.path.exists(destination):
                shutil.copytree(source, destination)
                print(f"       Copied directory: {item}/")
            else:
                print(f"       Directory {item}/ already exists. Skipping.")
        else:
            if not os.path.exists(destination):
                shutil.copy2(source, destination)
                print(f"       Copied file: {item}")
                
    print("\n[SUCCESS] Dataset is ready in the 'data/' folder!")

if __name__ == "__main__":
    download_and_setup_dataset()

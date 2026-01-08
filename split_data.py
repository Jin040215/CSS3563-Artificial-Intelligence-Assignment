import os
import shutil
import glob
import numpy as np
from sklearn.model_selection import train_test_split

# --- CONFIGURATION ---
# Path to your original download (where 'Train' and 'Test' folders are)
SOURCE_ROOT = '../skin cancer'  # Adjust this path if your source is elsewhere

# Destination folder for this specific code version
DEST_ROOT = './dataset_split'

CLASSES = [
    'actinic keratosis', 'basal cell carcinoma', 'dermatofibroma', 'melanoma', 
    'nevus', 'pigmented benign keratosis', 'seborrheic keratosis', 
    'squamous cell carcinoma', 'vascular lesion'
]

def create_split():
    if os.path.exists(DEST_ROOT):
        print(f"Folder '{DEST_ROOT}' already exists. Skipping split to prevent duplicates.")
        return

    print("--- 1. Merging and Splitting Data (70/15/15) ---")
    
    # Create destination folders
    for split in ['train', 'val', 'test']:
        for cls in CLASSES:
            os.makedirs(os.path.join(DEST_ROOT, split, cls), exist_ok=True)

    for cls in CLASSES:
        # Collect ALL images from source
        all_images = []
        train_source = os.path.join(SOURCE_ROOT, 'Train', cls)
        test_source = os.path.join(SOURCE_ROOT, 'Test', cls)
        
        if os.path.exists(train_source):
            all_images.extend(glob.glob(os.path.join(train_source, '*.*')))
        if os.path.exists(test_source):
            all_images.extend(glob.glob(os.path.join(test_source, '*.*')))

        total = len(all_images)
        if total == 0:
            print(f"Warning: No images found for {cls}")
            continue

        # 1. Split Train (70%) vs Temp (30%)
        train_imgs, temp_imgs = train_test_split(all_images, train_size=0.70, shuffle=True, random_state=42)
        
        # 2. Split Temp into Val (15%) and Test (15%)
        # Since Temp is 30% of total, splitting it in half (0.5) gives 15% each.
        val_imgs, test_imgs = train_test_split(temp_imgs, test_size=0.50, shuffle=True, random_state=42)

        print(f"Class '{cls}': {len(train_imgs)} Train, {len(val_imgs)} Val, {len(test_imgs)} Test")

        # Helper function to copy
        def copy_files(files, split_name):
            for f in files:
                shutil.copy(f, os.path.join(DEST_ROOT, split_name, cls, os.path.basename(f)))

        copy_files(train_imgs, 'train')
        copy_files(val_imgs, 'val')
        copy_files(test_imgs, 'test')

    print(f"\n✅ Data prepared in '{DEST_ROOT}'. You can now run train.py.")

if __name__ == "__main__":
    create_split()
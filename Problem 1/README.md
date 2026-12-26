# Paediatric Chest X-Ray Pneumonia Classification using CNN


## Problem statement

The dataset comprises 5,863 JPEG X-Ray images and is categorised into two types (Pneumonia and Normal), organised into three folders: train, test, and val. Each folder contains subfolders for each image type.

These chest X-ray images (anterior-posterior view) were sourced from paediatric patients aged one to five years at a renowned hospital. The X-rays were part of the routine clinical care of these patients. 

As a data scientist working in the healthcare industry, your task is to develop a convolutional neural network (CNN) model that can classify medical images into their respective categories. The model should be able to accurately identify the type of medical image shown in an image, based on the image itself. 


## 1. Project Overview
This project develops a custom **Convolutional Neural Network (CNN)** using TensorFlow/Keras in Google Colab to classify paediatric anterior-posterior chest X-ray images into two categories: **NORMAL** (`0`) and **PNEUMONIA** (`1`).

Because this is a healthcare screening task, the pipeline prioritizes both strong class separation (**AUC-ROC** / **AUC-PR**) and a balanced view of **sensitivity (recall)** and **specificity**, ensuring that training decisions are grounded in leak-free, statistically reliable validation data.

---

## 2. Dataset & Environment

- **Dataset Source:** Provided course dataset via Google Drive (`FILE_ID: 1219EeGE1XTJVXYaulynJSa3BXGsbNCLx`). Additionally uploaded as a Release (v1.0-dataset - Problem 1 Dataset (Chest X-Ray))
- **Total Images:** 5,863 JPEG anterior-posterior chest X-ray images from paediatric patients aged 1 to 5 years
- **Original Directory Structure:** Organized into `train/`, `val/`, and `test/`, each containing `NORMAL/` and `PNEUMONIA/` subfolders
- **Compute Environment:** Google Colab with **T4 GPU** acceleration (`Python 3.13`, TensorFlow/Keras, Scikit-learn, Matplotlib, Seaborn)

### Final Data Splits
| Split | Total Images | `NORMAL` (0) | `PNEUMONIA` (1) | Source |
| :--- | :---: | :---: | :---: | :--- |
| **Training** | 4,173 | — | — | 80% of original `train/` (`seed=42`) |
| **Validation** | 1,043 | 249 (23.9%) | 794 (76.1%) | 20% of original `train/` (`seed=42`) |
| **Test** | 624 | 234 (37.5%) | 390 (62.5%) | Original `test/` (completely untouched) |

*Note: Overall `train/` contained **5,216** images (`NORMAL`: 1,341 / ~25.7%, `PNEUMONIA`: 3,875 / ~74.3%).*

---

## 3. Methodology & Design Rationale (What, How, and Why)

### 3.1 Automated Data Ingestion (Cell 1)
- Downloaded the zip archive directly into Colab using `gdown`, extracted it to `/content/data`, and programmatically searched for the root folder containing `train`, `test`, and `val`. This avoids manual uploads and prevents path-breakage caused by nested folders inside zip archives.

### 3.2 Leak-Free 80/20 Train/Validation Split (Cell 2)
- Loaded `train_ds` and `val_ds` from `train/` using `tf.keras.preprocessing.image_dataset_from_directory` with `validation_split=0.2`, `seed=42`, and `shuffle=True`. Kept `test_ds` strictly separate with `shuffle=False`. Resized all images to `180×180×3` (`color_mode="rgb"`) with `BATCH_SIZE = 32`.
- **Reason of refined splitting:** The provided `val/` directory contains only 16 images, where a single misclassified image swings validation accuracy by 6.25%, causing noisy `val_loss`, unreliable AUC curves, and erratic callback behavior (`EarlyStopping`, `ReduceLROnPlateau`, `ModelCheckpoint`). Carving out 20% (1,043 images) from `train/` provides a stable, representative validation set (~0.1% per image) while keeping `test/` untouched for unbiased final evaluation. Resizing standardizes input dimensions for the CNN. Using `cache().prefetch(AUTOTUNE)` prevents CPU/disk bottlenecks so the T4 GPU stays utilized. Keeping `test/` unshuffled ensures predicted probabilities align cleanly with ground-truth labels during evaluation.

### 3.3 Class Imbalance Handling (Cell 3)
- Computed balanced class weights directly from `train/` counts using `sklearn.utils.class_weight.compute_class_weight`.
  - `NORMAL` (1,341 images): **`1.9448`**
  - `PNEUMONIA` (3,875 images): **`0.6730`**
- Because Pneumonia scans outnumber Normal scans nearly 3-to-1, an unweighted model can achieve artificially high accuracy by favoring the majority class. Class weighting penalizes errors on Normal scans more heavily during backpropagation.

### 3.4 Data Augmentation & Custom CNN Architecture (Cell 4)
- Built a 4-block custom CNN (**423,361 total parameters**; 422,401 trainable, 960 non-trainable) with GPU-accelerated augmentation layers placed inside the model:
  1. **Data Augmentation (active only during training):** `RandomFlip("horizontal")`, `RandomRotation(0.05)`, `RandomZoom(0.1)`, `RandomContrast(0.1)`
  2. **Normalization:** `Rescaling(1./255)`
  3. **Feature Extractor (4 Blocks):** `Conv2D(filters, 3×3, padding="same", activation="relu")` → `BatchNormalization()` → `MaxPooling2D()` with filter progression `32 → 64 → 128 → 256`
  4. **Classification Head:** `GlobalAveragePooling2D()` → `Dense(128, activation="relu")` → `Dropout(0.5)` → `Dense(1, activation="sigmoid")`
- **Why:**
  - On-GPU augmentation expands effective dataset diversity and reduces overfitting without bloating disk storage.
  - `BatchNormalization` stabilizes layer activations and speeds up convergence.
  - `GlobalAveragePooling2D` drastically reduces parameter count compared to `Flatten()`, acting as a structural regularizer against overfitting.
  - `Dropout(0.5)` forces redundant representations before the final binary sigmoid output.

### 3.5 Training Configuration & Callbacks
- **Optimizer & Loss:** `Adam(learning_rate=1e-3)` with `binary_crossentropy`
- **Tracked Metrics:** `accuracy`, `precision`, `recall`, `auc_roc` (ROC curve), and `auc_pr` (Precision-Recall curve)
- **Callbacks:**
  - `EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)` — halts training after 5 consecutive epochs without validation loss improvement to prevent overfitting.
  - `ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6)` — halves the learning rate when loss plateaus so the optimizer can settle into a sharper minimum.
  - `ModelCheckpoint("best_pneumonia_cnn.keras", monitor="val_auc_roc", mode="max", save_best_only=True)` — independently saves the checkpoint with the strongest class-ranking performance (`val_auc_roc`).

### 3.6 Evaluation & Threshold Analysis (Cells 5–7)
- Evaluated the model on the untouched 624-image `test/` set using classification reports, confusion matrices, ROC/PR curves, and prediction probability histograms. Compared the `EarlyStopping` checkpoint (Epoch 6), a validation-tuned Youden's J threshold (`0.6029`), and the `ModelCheckpoint` best-AUC checkpoint (Epoch 10). The reason is accuracy alone can hide severe class bias in medical imaging. Inspecting **AUC-ROC**, **AUC-PR**, per-class **Recall**, and probability distributions reveals whether errors come from poor feature learning or simply a poorly calibrated decision threshold.

---

## 4. Problems Encountered & How They Were Solved

### Problem 1: Original Validation Set Was Too Small (16 Images)
- **Issue:** The provided `val/` directory contained only 16 images. With so few samples, a single flipped prediction swings validation accuracy by **6.25%**, making `val_loss` noisy and causing callbacks (`EarlyStopping`, `ReduceLROnPlateau`, `ModelCheckpoint`) to make erratic decisions based on luck rather than true generalization.
- **Solution:** Explained the issue to the course faculty and obtained permission to carve out a **20% validation split (1,043 images)** from `train/` while keeping `test/` (624 images) untouched.


### Problem 2: Validation Set Contained Only One Class (`val_auc_roc: 0.0000`)
- **Issue:** During the first GPU training run, every epoch reported `val_auc_roc: 0.0000`, `val_precision: 1.0000`, and `val_accuracy == val_recall`.
- **Root Cause:** In Cell 2, `val_ds` was created with `shuffle=False` alongside `validation_split=0.2`. When unshuffled, Keras sorts files alphabetically (`NORMAL` first, `PNEUMONIA` last) and assigns the last 20% to validation. Because `PNEUMONIA` is ~74% of `train/`, the entire validation set became **100% Pneumonia and 0% Normal**, breaking AUC calculation and mismatching the split seed with `train_ds` (`shuffle=True`).
- **Solution:** Updated `val_ds` to use `shuffle=True` with the exact same `seed=42` as `train_ds` (while keeping `test_ds` unshuffled). Added an explicit sanity check printing validation class counts, confirming both classes were properly represented (`NORMAL`: 249, `PNEUMONIA`: 794).

### Problem 3: `EarlyStopping` Restored a Skewed Checkpoint (Epoch 6 vs. Epoch 10)
- **Issue:** Training stopped automatically at **Epoch 11 of 20** because `val_loss` did not beat Epoch 6's `0.0826` for 5 consecutive epochs. Evaluating the restored Epoch 6 weights on `test/` gave a deceptive **77.72% accuracy** despite a strong **0.9425 AUC-ROC**—it caught 98.97% of Pneumonia cases but misclassified over half of Normal X-rays (**42.31% recall**).
- **Attempted Fix (Threshold Tuning):** Tuned the decision threshold on `val_ds` using **Youden's J statistic** (`sensitivity + specificity - 1`), yielding threshold `0.6029`. This nudged test accuracy to **80.93%** and Normal recall to **52.14%**, which was still under-calibrated.
- **Final Solution:** Loaded and evaluated the **Epoch 10 checkpoint** saved separately by `ModelCheckpoint(monitor="val_auc_roc")` (`val_auc_roc = 0.9936`). This eliminated the severe bias, jumping test accuracy to **89.90%** with balanced recall on both classes (**86.32% Normal**, **92.05% Pneumonia**).

### Minor Warning Observed (Non-Blocking)
- Keras logged a `UserWarning`: `` `shuffle=True` was passed, but will be ignored since the data `x` was provided as a tf.data.Dataset ``. This is expected and harmless because shuffling is already handled inside `image_dataset_from_directory`.

---

## 5. Results & Evaluation (Test Set, `n = 624`)

### 5.1 Training Summary
- **Epochs Executed:** 11 / 20 (stopped early via `patience=5` on `val_loss`)
- **Best `val_loss` Checkpoint (Epoch 6):** `val_loss = 0.0826`, `val_accuracy = 0.9712`, `val_auc_roc = 0.9930`
- **Best `val_auc_roc` Checkpoint (Epoch 10, Final Model):** `val_auc_roc = 0.9936`, `val_auc_pr = 0.9979`, `val_accuracy = 0.9185`, `val_precision = 0.9930`, `val_recall = 0.8992`

### 5.2 Model Selection Comparison (Test Set)
| Model Checkpoint | Threshold | Accuracy | Normal Recall | Pneumonia Recall | Macro F1 | AUC-ROC | AUC-PR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Epoch 6 (best `val_loss`) | `0.5000` | 77.72% | 42.31% | **98.97%** | 0.7175 | 0.9425 | 0.9613 |
| Epoch 6 (best `val_loss`) | `0.6029` *(Youden's J)* | 80.93% | 52.14% | 98.21% | 0.7689 | 0.9425 | 0.9613 |
| **Epoch 10 (best `val_auc_roc`, Final)** | **`0.5000`** | **89.90%** | **86.32%** | 92.05% | **0.8922** | **0.9547** | **0.9695** |

### 5.3 Final Model Classification Report — Epoch 10 (`Threshold = 0.5`)
| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **NORMAL** | 0.8670 | 0.8632 | 0.8651 | 234 |
| **PNEUMONIA** | 0.9182 | 0.9205 | 0.9193 | 390 |
| **Accuracy** | | | **0.8990** | **624** |
| **Macro Avg** | 0.8926 | 0.8919 | 0.8922 | 624 |
| **Weighted Avg** | 0.8990 | 0.8990 | 0.8990 | 624 |

- **Test AUC-ROC:** `0.9547`
- **Test AUC-PR:** `0.9695`

---

## 6. Key Findings
1. **Validation design directly determines training reliability:** Replacing the 16-image `val/` set with a 1,043-image split—and verifying both classes were present—was essential for stable loss tracking and meaningful AUC evaluation.
2. **Checkpoint selection metric matters more than stopping early:** Relying solely on `val_loss` returned an overly aggressive Epoch 6 model (high false-positive rate on healthy lungs). Monitoring `val_auc_roc` produced a far better-calibrated Epoch 10 model (+12.18% accuracy, +0.1747 macro F1 on `test/`).
3. **Clinical trade-off:** The final model maintains high **Pneumonia recall (92.05%)** while keeping **Normal recall strong (86.32%)**. In a real hospital triage setting, the decision threshold can be lowered slightly below `0.5` if clinicians prefer catching nearly every potential Pneumonia case at the cost of extra follow-up reviews.

---

## 7. Generated Artifacts
- `training_curves.png` — Training vs. validation Loss, Accuracy, and AUC-ROC across epochs
- `confusion_matrix_final.png` — Confusion matrix for the final Epoch 10 model on `test/`
- `roc_pr_curves_final.png` — Test-set ROC and Precision-Recall curves (Epoch 10)
- `probability_distribution_final.png` — Predicted Pneumonia probability histogram split by actual class (Epoch 10)
- `best_pneumonia_cnn.keras` — Saved Keras model checkpoint from Epoch 10

---

## 8. How to Run
1. Open the `.ipynb` notebook in **Google Colab**.
2. Go to **Runtime → Change runtime type** and select **T4 GPU**.
3. Run all cells sequentially (`Runtime → Run all`) to download the dataset, apply the 80/20 split, compute class weights, train the CNN, generate evaluation plots, and evaluate `best_pneumonia_cnn.keras` on the 624-image test set.

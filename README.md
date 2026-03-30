# 3LC x MNNIT AI Hackathon — Chihuahua vs Muffin

## Team Information
- **Team Name:** Numero Uno
- **Member:** Jaya Arora
- **Email:** jayaarora2402@gmail.com
- **Competition:** 3LC x MNNIT AI Hackathon — Data-Centric AI Challenge

---

## Results
| Submission | Public Score | Notes |
|---|---|---|
| Baseline (100 labeled) | 0.75506 | First run, 100 labeled images |
| Auto-labeled (3733 images) | 0.78209 | Pseudo-labeling all undefined images |

---

## Project Structure
```
Starter_Kit/
├── train.py               # Original 3LC training script
├── train_csv.py           # Modified training script using autolabels.csv
├── predict.py             # Generates submission.csv for Kaggle
├── register_tables.py     # Registers data into 3LC tables
├── save_labels.py         # Auto-labels undefined images using trained model
├── auto_label.py          # Earlier version of labeling script
├── config.yaml            # Competition configuration
├── autolabels.csv         # Auto-generated labels for all 3733 images
├── best_model.pth         # Best trained model checkpoint
├── submission.csv         # Final Kaggle submission file
├── README.md              # This file
├── writeup.md             # Detailed writeup
└── screenshots/           # 3LC Dashboard screenshots
```

---

## Approach

### Data-Centric AI Workflow

This competition required improving model accuracy by improving **data quality**, not the model architecture (ResNet-18 was fixed).

#### Step 1: Baseline Training
- Registered 3,733 training images into 3LC tables
- Only 100 images were labeled (50 chihuahua, 50 muffin)
- 3,633 images were "undefined" (unlabeled)
- Trained ResNet-18 from scratch → **74.90% validation accuracy**
- Submitted to Kaggle → **0.75506 public score**

#### Step 2: Data Analysis with 3LC Dashboard
- Ran `3lc service` to start local Object Service
- Opened 3LC Dashboard at https://dashboard.3lc.ai
- Inspected 3D UMAP embeddings from the first training run
- Observed clustering of chihuahua and muffin images in embedding space
- Used model predictions and confidence scores to understand data distribution

#### Step 3: Pseudo-Labeling (Auto-Labeling)
- Wrote `save_labels.py` to automatically label all undefined images
- Used the trained model to predict labels for all 3,633 undefined images
- Model predicted: **2,041 chihuahua** and **1,692 muffin**
- Saved labels to `autolabels.csv`

#### Step 4: Retrain with Full Dataset
- Trained `train_csv.py` using all 3,733 labeled images
- Best validation accuracy: **79.90%**
- Submitted to Kaggle → **0.78209 public score** (+2.7% improvement)

---

## What is Data-Centric AI?

Traditional ML focuses on improving the model architecture. Data-Centric AI focuses on improving the **data** used to train the model.

In this competition:
- The model (ResNet-18) was **fixed** — we couldn't change it
- We improved accuracy by **labeling more data** strategically
- We used **3LC embeddings** to understand how the model sees the data
- We used **pseudo-labeling** to expand the training set from 100 → 3,733 images

---

## 3LC Tools Used
- **Tables** — versioned datasets with per-sample labels and weights
- **Runs** — experiment tracking with per-sample metrics
- **Embeddings** — 3D UMAP visualization of model features
- **Dashboard** — visual inspection of data and model behavior

---

## Environment Setup
```bash
# Python 3.12.4, macOS Apple Silicon (M-series)
python3 -m venv 3lc-env
source 3lc-env/bin/activate
pip install torch torchvision torchaudio
pip install 3lc joblib pytz umap-learn
3lc login <api_key>
```

---

## How to Reproduce
```bash
# 1. Register data
python register_tables.py

# 2. First training run
python train.py

# 3. Auto-label undefined images
python save_labels.py

# 4. Retrain with all labeled data
python train_csv.py

# 5. Generate submission
python predict.py
```

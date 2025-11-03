# 🕵️ Day 08 — Credit Card Fraud Detection  

This project focuses on detecting fraudulent credit card transactions using a **Random Forest Classifier**.  
The goal is to handle **imbalanced data**, preprocess transactions effectively, and visualize performance metrics.  

---

## 📊 Overview
Credit card fraud detection is a real-world challenge in financial analytics.  
The dataset contains highly imbalanced classes — only **0.17%** of transactions are fraudulent — requiring  
careful preprocessing and evaluation using metrics beyond accuracy (like Recall and ROC-AUC).  

---

## ⚙️ Workflow
1. **Data Loading & Exploration** – Checked shape, class imbalance, and basic insights.  
2. **Preprocessing & Scaling** – Standardized features for model efficiency.  
3. **Model Training** – Used `RandomForestClassifier` to capture non-linear patterns.  
4. **Evaluation & Visualization** – Measured ROC AUC and plotted the Confusion Matrix.  

---

## 🧠 Tech Stack
`Python` | `Pandas` | `Scikit-learn` | `Matplotlib` | `Seaborn`  

---

## 📈 Key Metrics
- **ROC AUC:** Measures model discrimination ability.  
- **Precision & Recall:** Balance between false alarms and missed frauds.  
- **Confusion Matrix:** Visual breakdown of predictions.  

---

## 🧩 Files
- `run_fraud_detection.py` — Main training and evaluation script.  
- `creditcard.csv` — Dataset (from Kaggle).  
- `fraud_confusion_matrix.png` — Output visualization.  

---

## 🚀 Run This Project
```bash
python3 -m pip install pandas scikit-learn matplotlib seaborn  
python3 run_fraud_detection.py
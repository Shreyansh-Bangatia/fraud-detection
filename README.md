# 🛡️ Fraud Detection Using Machine Learning — Complete Beginner's Guide

A complete, beginner-friendly guide to building and deploying an end-to-end **Machine Learning Fraud Detection Web App** in Python, based on the YouTube tutorial:
**[Fraud Detection Using Machine Learning – Full Python Data Science Project (94% Accuracy)](https://www.youtube.com/watch?v=4Od5_z28iIE)**.

Whether you are completely new to Python, Machine Learning, or deploying web apps, this README explains **every file, every line of code, every ML concept, and every click needed to put your app live on the web**.

---

## Table of Contents
1. [What Does This Project Do?](#1-what-does-this-project-do)
2. [Project Files Explained](#2-project-files-explained)
3. [Understanding the Dataset](#3-understanding-the-dataset)
4. [Step-by-Step Code Walkthrough (Training Notebook)](#4-step-by-step-code-walkthrough-training-notebook)
5. [How the Streamlit Web App Works](#5-how-the-streamlit-web-app-works)
6. [How to Deploy Live on the Web (Free via Streamlit Cloud)](#6-how-to-deploy-live-on-the-web-free-via-streamlit-cloud)
7. [Alternative Deployment: Local Computer or Google Cloud Run](#7-alternative-deployment-local-computer-or-google-cloud-run)
8. [Swapping in the Real Kaggle-Trained Model](#8-swapping-in-the-real-kaggle-trained-model)
9. [Common Beginner Errors & Fixes](#9-common-beginner-errors--fixes)
10. [Beginner Glossary](#10-beginner-glossary)
11. [Next Steps to Improve the Model](#11-next-steps-to-improve-the-model)

---

## 1. What Does This Project Do?

This project builds an AI system that looks at a financial transaction—such as the transaction type, dollar amount, and account balances before and after—and predicts whether it is:
- **`0` — Legitimate (Not Fraud)**
- **`1` — Potentially Fraudulent**

It walks through the **entire real-world Data Science lifecycle**:
1. **Load & Explore** 6.3+ million mobile-money transactions (`pandas`, `matplotlib`, `seaborn`).
2. **Discover Patterns** (e.g., fraud almost exclusively happens in `TRANSFER` and `CASH_OUT` transactions, often draining the sender's balance to `0`).
3. **Preprocess & Train** a `scikit-learn` Machine Learning `Pipeline` using `LogisticRegression` configured for extreme class imbalance.
4. **Save the Model** into a portable file (`fraud_detection_pipeline.pkl`) using `joblib`.
5. **Deploy a Web App** (`fraud_detection.py`) using `Streamlit` so anyone with a browser can test transactions interactively.

---

## 2. Project Files Explained

| File | What It Is | Do You Upload It to GitHub? |
| --- | --- | --- |
| `fraud_detection.py` | The Python web application built with **Streamlit** that displays the input form and runs predictions. | **Yes** |
| `requirements.txt` | Lists the exact Python libraries (`streamlit`, `pandas`, `scikit-learn`, `joblib`) needed so the web host installs the right environment automatically. | **Yes** |
| `fraud_detection_pipeline.pkl` | Your saved, trained Machine Learning pipeline (preprocessing + classifier bundled together, only ~4 KB). | **Yes** |
| `README.md` | This documentation file (GitHub displays it automatically on your repository homepage). | **Yes (Recommended)** |
| `analysis_model.ipynb` | The Colab/Jupyter notebook used to explore data, plot charts, train the model, and export `.pkl`. | Optional |
| `AIML_Dataset.csv` | The raw 6.3M-row Kaggle dataset (~470 MB). | **No** (too large for GitHub; only needed during training) |

---

## 3. Understanding the Dataset

- **Dataset Name:** *Fraud Detection Dataset* by Aman Ali Siddiqui on Kaggle (modeled after the PaySim mobile money simulation).
- **Size:** ~6,362,620 rows × 11 columns.
- **Filename used in the notebook:** `AIML_Dataset.csv`

### Every Column Explained

| Column | Data Type | Plain-English Meaning | Used by Model? |
| --- | --- | --- | --- |
| `step` | Integer | Time unit (`1 step = 1 hour` of simulation). | Dropped (fraud is spread evenly over time) |
| `type` | Text | Transaction category: `PAYMENT`, `TRANSFER`, `CASH_OUT`, `CASH_IN`, or `DEBIT`. | **Yes** (Categorical feature) |
| `amount` | Float | Transaction amount. | **Yes** (Numeric feature) |
| `nameOrig` | Text | Unique account ID of the **sender**. | Dropped (IDs don't generalize to new users) |
| `oldbalanceOrg` | Float | Sender's account balance **before** the transaction. | **Yes** (Numeric feature) |
| `newbalanceOrig` | Float | Sender's account balance **after** the transaction. | **Yes** (Numeric feature) |
| `nameDest` | Text | Unique account ID of the **receiver**. | Dropped (IDs don't generalize) |
| `oldbalanceDest` | Float | Receiver's account balance **before** the transaction. | **Yes** (Numeric feature) |
| `newbalanceDest` | Float | Receiver's account balance **after** the transaction. | **Yes** (Numeric feature) |
| `isFraud` | `0` or `1` | **Target label** we want to predict (`1` = Fraud, `0` = Legitimate). | **Target (`y`)** |
| `isFlaggedFraud` | `0` or `1` | Legacy rule-based flag (flags transfers > 200,000). | Dropped (not a raw input) |

---

## 4. Step-by-Step Code Walkthrough (Training Notebook)

### Step 1: Imports & Plot Styling (`03:07 – 03:54`)
```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import warnings
warnings.filterwarnings("ignore")
sns.set(style="whitegrid")
```
- **`pandas` (`pd`)**: Loads and manipulates spreadsheet-like tables (`DataFrame`).
- **`numpy` (`np`)**: Fast math functions (we use `np.log1p` to tame skewed dollar amounts).
- **`matplotlib.pyplot` (`plt`)** & **`seaborn` (`sns`)**: Create charts and graphs.
- **`warnings.filterwarnings("ignore")`**: Hides harmless library warnings so outputs stay clean.
- **`sns.set(style="whitegrid")`**: Gives charts a clean white background with light gridlines.

---

### Step 2: Load & Inspect the Data (`03:54 – 04:54`)
```python
df = pd.read_csv("AIML_Dataset.csv")
df.head()
df.info()
```
- `pd.read_csv(...)` reads the CSV file into `df`.
- `df.head()` displays the first 5 rows so you can see real examples.
- `df.info()` prints column names, data types (`int64`, `float64`, `object`), and memory usage.

---

### Step 3: Check Class Imbalance & Missing Values (`04:54 – 07:08`)
```python
df["isFraud"].value_counts()
df["isFlaggedFraud"].value_counts()
df.isnull().sum().sum()
df.shape[0]
round((df["isFraud"].value_counts()[1] / df.shape[0]) * 100, 2)
```
- **`df.isnull().sum().sum()`**: Counts every missing cell in the entire dataset (`0` here—no cleanup needed!).
- **Fraud rate (`~0.13%`)**: Only ~13 out of every 10,000 transactions are fraud.

> [!IMPORTANT]
> **Why Class Imbalance Is Tricky:** A naive model that always guesses `0` (Not Fraud) would score **99.87% accuracy** while catching **zero** frauds! That is why we use `stratify=y` when splitting and `class_weight="balanced"` when training.

---

### Step 4: Exploratory Data Analysis & Visualizations (`07:08 – 12:35`)
```python
# Count of each transaction type
df["type"].value_counts().plot(kind="bar", title="Transaction Types", color="skyblue")
plt.xlabel("Transaction Type")
plt.ylabel("Count")
plt.show()

# Average fraud rate per transaction type
fraud_by_type = df.groupby("type")["isFraud"].mean().sort_values(ascending=False)
fraud_by_type.plot(kind="bar", title="Fraud Rate by Type", color="salmon")
plt.ylabel("Fraud Rate")
plt.show()
```
- **Major Insight:** Virtually **100% of fraud occurs only in `TRANSFER` and `CASH_OUT`**.

```python
# Summary statistics & log-scaled histogram of amounts
df["amount"].describe().astype(int)

sns.histplot(np.log1p(df["amount"]), bins=100, kde=True, color="green")
plt.title("Transaction Amount Distribution (log scale)")
plt.xlabel("Log(Amount + 1)")
plt.show()

# Boxplot comparing amounts under 50k for Fraud vs. Not Fraud
sns.boxplot(data=df[df["amount"] < 50000], x="isFraud", y="amount")
plt.title("Amount vs isFraud (Filtered under 50k)")
plt.show()
```
- **Why `np.log1p(df["amount"])`?** Most transactions are small while a few are huge (millions). Applying $\log(x + 1)$ compresses extreme values so you can see the distribution clearly without crashing on `0`.

---

### Step 5: Balance Differences & Time Analysis (`12:35 – 16:38`)
```python
df["balanceDiffOrig"] = df["oldbalanceOrg"] - df["newbalanceOrig"]
df["balanceDiffDest"] = df["newbalanceDest"] - df["oldbalanceDest"]
(df["balanceDiffOrig"] < 0).sum()
(df["balanceDiffDest"] < 0).sum()
```
- Measures how much the sender's and receiver's balances actually changed, and counts negative discrepancies.

```python
frauds_per_step = df[df["isFraud"] == 1]["step"].value_counts().sort_index()
plt.plot(frauds_per_step.index, frauds_per_step.values, label="Frauds per Step")
plt.xlabel("Step (Time)")
plt.ylabel("Number of Frauds")
plt.title("Frauds Over Time")
plt.grid(True)
plt.show()

df.drop(columns="step", inplace=True)
```
- Plots frauds across time steps and drops `step` since there is no strong time pattern.

---

### Step 6: User Behavior, Correlation Heatmap & Zero-Balance Anomalies (`16:38 – 23:25`)
```python
top_senders = df["nameOrig"].value_counts().head(10)
top_receivers = df["nameDest"].value_counts().head(10)
fraud_users = df[df["isFraud"] == 1]["nameOrig"].value_counts().head(10)

fraud_types = df[df["type"].isin(["TRANSFER", "CASH_OUT"])]
sns.countplot(data=fraud_types, x="type", hue="isFraud")
plt.title("Fraud Distribution in Transfer & Cash Out")
plt.show()

corr = df[["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "isFraud"]].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Matrix")
plt.show()

zero_after_transfer = df[
    (df["oldbalanceOrg"] > 0) &
    (df["newbalanceOrig"] == 0) &
    (df["type"].isin(["TRANSFER", "CASH_OUT"]))
]
len(zero_after_transfer)
```
- **Correlation Heatmap:** Values range from `-1.0` (strong negative correlation) to `+1.0` (strong positive correlation); `0.0` means no linear relationship.
- **Zero-Balance Anomaly:** Identifies transactions where a sender had money (`oldbalanceOrg > 0`), performed a `TRANSFER` or `CASH_OUT`, and was left with `0`—a hallmark of account-draining fraud.

---

### Step 7: Feature Selection & Scikit-Learn Pipeline (`23:25 – 29:18`)
```python
df_model = df.drop(["nameOrig", "nameDest", "isFlaggedFraud"], axis=1)

categorical = ["type"]
numeric = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]

y = df_model["isFraud"]
X = df_model.drop("isFraud", axis=1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(drop="first"), categorical)
    ],
    remainder="drop"
)

pipeline = Pipeline([
    ("prep", preprocessor),
    ("clf", LogisticRegression(class_weight="balanced", max_iter=1000))
])
```
Here is what every piece does:
- **`train_test_split(..., test_size=0.3, stratify=y)`**: Trains on **70%** of the data and tests on **30%** unseen data. `stratify=y` preserves the exact 0.13% fraud ratio in both sets.
- **`StandardScaler()`**: Rescales numeric columns to mean `0` and standard deviation `1` so large balances don't overpower smaller numbers.
- **`OneHotEncoder(drop="first")`**: Converts text categories (`type`) into `0`/`1` columns that math models can read.
- **`ColumnTransformer(..., remainder="drop")`**: Routes numeric columns to `StandardScaler`, categorical columns to `OneHotEncoder`, and drops everything else.
- **`Pipeline`**: Bundles preprocessing + model into **one single object**. When your web app calls `model.predict(input_data)`, the exact same scaling and encoding run automatically!
- **`LogisticRegression(class_weight="balanced", max_iter=1000)`**:
  - `class_weight="balanced"` gives rare fraud examples much higher weight so the model learns to catch them instead of ignoring them.
  - `max_iter=1000` allows enough iterations for the optimizer to converge.

---

### Step 8: Train, Evaluate & Save the Model (`29:18 – 33:45`)
```python
pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)

print(classification_report(y_test, y_pred))
confusion_matrix(y_test, y_pred)
pipeline.score(X_test, y_test) * 100

import joblib
joblib.dump(pipeline, "fraud_detection_pipeline.pkl")
```
#### How to Read Your Evaluation Metrics
- **Accuracy (~94.6%)**: Percentage of all test transactions predicted correctly.
- **Confusion Matrix (2×2 table):**
  - **True Negative (TN):** Legitimate → predicted Legitimate.
  - **False Positive (FP):** Legitimate → falsely flagged as Fraud (false alarm).
  - **False Negative (FN):** Fraud → missed as Legitimate (most dangerous!).
  - **True Positive (TP):** Fraud → correctly caught!
- **Recall (for class `1`):** $\frac{\text{TP}}{\text{TP} + \text{FN}}$ — percentage of *real frauds* the model catches (~94%).
- **Precision (for class `1`):** $\frac{\text{TP}}{\text{TP} + \text{FP}}$ — percentage of *fraud alerts* that were actually fraud. With `class_weight="balanced"` on a 0.13% fraud dataset, precision is low (more false alarms) in exchange for catching almost all real fraud.
- **`joblib.dump(...)`**: Saves the entire trained pipeline to disk as `fraud_detection_pipeline.pkl`.

---

## 5. How the Streamlit Web App Works

`fraud_detection.py` turns your saved `.pkl` model into an interactive website in ~45 lines of Python:

1. **Loads the model once** using `@st.cache_resource` so clicking **Predict** is instant and doesn't reload the file every time.
2. **Displays form inputs:**
   - `st.selectbox(...)` — Dropdown for Transaction Type (`PAYMENT`, `TRANSFER`, `CASH_OUT`, `CASH_IN`, `DEBIT`).
   - `st.number_input(...)` — Number boxes for `amount`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, and `newbalanceDest`.
3. **Runs prediction on button click:**
   - Wraps user inputs into a 1-row `pd.DataFrame` with the **exact same column names** used during training.
   - Calls `model.predict(input_data)[0]`.
   - Shows a red warning banner (`st.error`) if `1`, or a green success banner (`st.success`) if `0`.

> [!TIP]
> **Bug Fixed from the Video:** In the original video, the dropdown listed `"DEPOSIT"` instead of `"CASH_IN"` and `"DEBIT"`. Because `"DEPOSIT"` doesn't exist in the Kaggle dataset, selecting it causes an `unknown category` crash. Our `fraud_detection.py` fixes this automatically so all 5 dataset transaction types work cleanly.

---

## 6. How to Deploy Live on the Web (Free via Streamlit Cloud)

This is the easiest, 100% free way to get a public `https://...streamlit.app` link—no credit card or cloud infrastructure needed!

### Step 1: Create a GitHub Repository
1. Go to https://github.com and sign in (or create a free account).
2. Click the **`+`** button in the top-right corner → **New repository**.
3. Name it something like `fraud-detection-app`, keep it **Public**, and click **Create repository**.

### Step 2: Upload Your Files
1. On your new repository page, click **uploading an existing file**.
2. Drag and drop these files into the browser window:
   - `fraud_detection.py`
   - `requirements.txt`
   - `fraud_detection_pipeline.pkl`
   - `README.md` (optional, recommended)
3. Click the green **Commit changes** button.

### Step 3: Deploy on Streamlit Community Cloud
1. Go to https://share.streamlit.io and sign in with your **GitHub** account.
2. Click **Create app** (or **New app**) → **Deploy a public app from GitHub**.
3. Fill in:
   - **Repository:** `<your-username>/fraud-detection-app`
   - **Branch:** `main`
   - **Main file path:** `fraud_detection.py`
4. Click **Deploy!**
5. Wait ~1–2 minutes while Streamlit installs the libraries in `requirements.txt`. Once done, your app is live on the web with a shareable URL!

### Step 4: Test Your Live App
Try these two test cases in your deployed app:
- **Legitimate test:** `PAYMENT`, Amount `500`, Sender Old `10000`, Sender New `9500`, Receiver Old `0`, Receiver New `0` → Should predict **`0` (Legitimate)**.
- **Fraud test:** `TRANSFER`, Amount `250000`, Sender Old `250000`, Sender New `0`, Receiver Old `0`, Receiver New `250000` → Should predict **`1` (Fraud)**.

---

## 7. Alternative Deployment: Local Computer or Google Cloud Run

### Run Locally on Your Computer
```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the app
streamlit run fraud_detection.py
```
Open `http://localhost:8501` in your browser.

### Deploy to Google Cloud Run (Scalable Container)
Place `fraud_detection.py`, `requirements.txt`, `fraud_detection_pipeline.pkl`, and `Dockerfile` in one folder, then run:
```bash
gcloud auth login
gcloud config set project YOUR_GCP_PROJECT_ID
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
gcloud run deploy fraud-detection-app \
  --source . \
  --region us-central1 \
  --allow-unauthenticated
```

---

## 8. Swapping in the Real Kaggle-Trained Model

If you started with the included demo `fraud_detection_pipeline.pkl` (trained on synthetic PaySim-style data), here is how to upgrade to the model trained on the full 6.3M-row Kaggle dataset:

1. Open the Colab notebook and upload `AIML_Dataset.csv` from Kaggle.
2. Run all cells through `joblib.dump(pipeline, "fraud_detection_pipeline.pkl")`.
3. Check the Colab `scikit-learn` version by running `import sklearn; print(sklearn.__version__)`.
4. Download `fraud_detection_pipeline.pkl` from Colab's left **Files** sidebar.
5. In your GitHub repo:
   - Upload the new `fraud_detection_pipeline.pkl` (overwriting the old one).
   - Update the `scikit-learn==...` line in `requirements.txt` to match the version from step 3.
6. Commit—Streamlit Community Cloud automatically redeploys within a minute!

---

## 9. Common Beginner Errors & Fixes

| Error | Why It Happens | How to Fix It |
| --- | --- | --- |
| `FileNotFoundError: AIML_Dataset.csv` | The CSV file isn't in the same folder as your notebook. | Upload `AIML_Dataset.csv` to Colab's Files sidebar (or check the exact spelling/capitalization). |
| `ValueError: Found unknown categories ['DEPOSIT']` | Selecting `"DEPOSIT"` when the model only learned `PAYMENT`, `TRANSFER`, `CASH_OUT`, `CASH_IN`, `DEBIT`. | Use the fixed `fraud_detection.py` included in this bundle. |
| `InconsistentVersionWarning` or unpickling error | The `scikit-learn` version used to train `.pkl` differs from the version installed on the server. | Pin `scikit-learn==<training_version>` in `requirements.txt`. |
| Colab runs out of RAM on 6.3M rows | Standard free Colab has ~12 GB RAM. | Avoid making extra copies of `df`, or test on a sample first (`df = df.sample(500_000, random_state=42)`). |

---

## 10. Beginner Glossary

- **DataFrame**: A 2D table (rows and columns) in `pandas`, like an Excel sheet in code.
- **EDA (Exploratory Data Analysis)**: Checking summaries and plotting charts to understand your data before training a model.
- **Feature (`X`)**: An input column the model uses to make a prediction (e.g., `amount`, `type`).
- **Target (`y`)**: The answer column you want to predict (`isFraud`).
- **Class Imbalance**: When one class (`0` = Not Fraud, 99.87%) vastly outnumbers the other (`1` = Fraud, 0.13%).
- **Stratified Split**: Splitting train and test data while keeping the exact same fraud percentage in both.
- **Standardization (`StandardScaler`)**: Shifting and scaling numbers so they have mean `0` and standard deviation `1`.
- **One-Hot Encoding**: Converting text labels into `0`/`1` numeric columns.
- **Pipeline**: A Scikit-Learn wrapper that chains preprocessing and the ML model into one deployable object.
- **Pickling / Serialization (`joblib`)**: Saving a trained Python model to a `.pkl` file so you can reuse it without retraining.
- **Streamlit**: A Python framework that turns Python scripts into interactive web apps without writing HTML/CSS/JavaScript.

---

## 11. Next Steps to Improve the Model

Once your app is live, try these upgrades to level up your portfolio project:
1. **Swap in a tree-based model** (`RandomForestClassifier`, `XGBoost`, or `LightGBM`) — these handle non-linear fraud patterns much better and drastically reduce false alarms (higher Precision).
2. **Use the engineered features** (`balanceDiffOrig` and `balanceDiffDest`) — in the video they were created during EDA but dropped by `ColumnTransformer(..., remainder="drop")`. Adding them to `numeric` usually boosts performance!
3. **Show fraud probability (`predict_proba`)** in Streamlit (e.g., *"87% chance of fraud"*) instead of only a hard `0`/`1`.
4. **Track PR-AUC (Precision-Recall AUC)** in addition to Accuracy, as PR-AUC is the industry standard for imbalanced fraud detection.

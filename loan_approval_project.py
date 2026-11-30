"""Loan Approval Prediction - Decision Tree vs Logistic Regression.

Needs loan_data.csv in the same folder (Kaggle "Loan Prediction Problem
Dataset", train file: 614 rows, 13 columns, target = Loan_Status Y/N).
Run: python loan_approval_project.py
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# ---- Load data ----------------------------------------------------------
df = pd.read_csv("loan_data.csv")
print(df.head())
print("Dataset shape:", df.shape)
print("Missing values:\n", df.isnull().sum())

# ---- Separate X and y ---------------------------------------------------
y = (df["Loan_Status"] == "Y").astype(int)          # 1 = Approved, 0 = Rejected
X = df.drop(columns=["Loan_Status", "Loan_ID"], errors="ignore")
num_cols = X.select_dtypes(include="number").columns
cat_cols = X.select_dtypes(exclude="number").columns

# ---- Preprocessing (same pipeline for training and prediction) ----------
def make_pre():
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])

models = {
    "Decision Tree": Pipeline([("pre", make_pre()),
                               ("m", DecisionTreeClassifier(max_depth=4, random_state=42))]),
    "Logistic Regression": Pipeline([("pre", make_pre()),
                                     ("m", LogisticRegression(max_iter=1000))]),
}

# ---- Train / test split, train, evaluate --------------------------------
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

rows = []
for name, model in models.items():
    model.fit(X_tr, y_tr)
    p = model.predict(X_te)
    rows.append([name, accuracy_score(y_te, p), precision_score(y_te, p),
                 recall_score(y_te, p), f1_score(y_te, p)])
results = pd.DataFrame(rows, columns=["Model", "Accuracy", "Precision", "Recall", "F1-score"])
print("\n", results.round(2).to_string(index=False))

# ---- Test cases and prediction ------------------------------------------
best = models[results.sort_values("Accuracy").iloc[-1]["Model"]]
base = X_te.iloc[[0]].copy()          # one real record used as the base applicant

def run(tag, **changes):
    rec = base.copy()
    for k, v in changes.items():
        rec[k] = v
    out = best.predict(rec)[0]
    print(f"{tag}: {changes} -> {'Approved' if out == 1 else 'Rejected'}")

run("TC-01 (valid values)")
run("TC-02 (credit history 1)", Credit_History=1)
run("TC-03 (credit history 0)", Credit_History=0)
run("TC-04 (different loan amount)", LoanAmount=300)
run("TC-05 (missing value)", LoanAmount=float("nan"))

import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

DATA_PATH = Path("UNSW_NB15_Dataset.csv")
ARTIFACT_DIR = Path("artifacts/rf_unsw")
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["label", "attack_cat"])
y = df["label"].astype(int)

cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
num_cols = [c for c in X.columns if c not in cat_cols]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ("num", "passthrough", num_cols),
    ]
)

X_train_proc = preprocessor.fit_transform(X_train)
X_test_proc = preprocessor.transform(X_test)

rf = RandomForestClassifier(
    n_estimators=100,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    n_jobs=-1,
    random_state=42,
)
rf.fit(X_train_proc, y_train)

y_pred = rf.predict(X_test_proc)
y_prob = rf.predict_proba(X_test_proc)[:, 1]

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_prob)
cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()
far = fp / (fp + tn)
dr = tp / (tp + fn)

metrics = {
    "accuracy": float(acc),
    "precision": float(prec),
    "recall_dr": float(rec),
    "f1": float(f1),
    "roc_auc": float(auc),
    "far": float(far),
    "dr": float(dr),
    "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
}

print(json.dumps(metrics, indent=2))
print("\nConfusion Matrix:\n", cm)
print(
    "\nClassification Report:\n",
    classification_report(y_test, y_pred, target_names=["Normal", "Attack"], digits=4),
)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Normal", "Attack"],
    yticklabels=["Normal", "Attack"],
    ax=axes[0],
)
axes[0].set_title("Binary Confusion Matrix (Random Forest)")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")

fpr, tpr, _ = roc_curve(y_test, y_prob)
axes[1].plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {auc:.4f})")
axes[1].plot([0, 1], [0, 1], color="navy", lw=1, linestyle="--")
axes[1].set_xlim([0.0, 1.0])
axes[1].set_ylim([0.0, 1.05])
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].set_title("ROC Curve (Binary RF)")
axes[1].legend(loc="lower right")
plt.tight_layout()
plt.savefig(ARTIFACT_DIR / "rf_binary_results.png", dpi=150)
plt.show()
plt.close()

feat_names = preprocessor.get_feature_names_out()
importances = rf.feature_importances_
idx = np.argsort(importances)[::-1][:15]
labels = [f.replace("num__", "").replace("cat__", "") for f in feat_names[idx]]

plt.figure(figsize=(9, 5.5))
sns.barplot(x=importances[idx], y=labels, palette="viridis")
plt.title("Top 15 Feature Importances (Binary Random Forest)")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig(ARTIFACT_DIR / "rf_feature_importance.png", dpi=150)
plt.show()
plt.close()

joblib.dump(preprocessor, ARTIFACT_DIR / "preprocessor.joblib")
joblib.dump(rf, ARTIFACT_DIR / "random_forest.joblib")
(ARTIFACT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
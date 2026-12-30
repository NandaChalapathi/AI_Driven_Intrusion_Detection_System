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
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

DATA_PATH = Path("UNSW_NB15_Dataset.csv")
ARTIFACT_DIR = Path("artifacts/rf_unsw_multiclass")
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["label", "attack_cat"])
le = LabelEncoder()
y = le.fit_transform(df["attack_cat"].astype(str))
class_names = list(le.classes_)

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
y_prob = rf.predict_proba(X_test_proc)

metrics = {
    "accuracy": float(accuracy_score(y_test, y_pred)),
    "precision_weighted": float(precision_score(y_test, y_pred, average="weighted", zero_division=0)),
    "recall_weighted": float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
    "f1_weighted": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
    "f1_macro": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
    "roc_auc_ovr_weighted": float(roc_auc_score(y_test, y_prob, multi_class="ovr", average="weighted")),
}

print(json.dumps(metrics, indent=2))
print(
    "\nClassification Report:\n",
    classification_report(y_test, y_pred, target_names=class_names, digits=4, zero_division=0),
)

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(11, 8.5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names,
)
plt.title("Multi-Class Confusion Matrix (Random Forest)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(ARTIFACT_DIR / "rf_multiclass_cm.png", dpi=150)
plt.show()
plt.close()

feat_names = preprocessor.get_feature_names_out()
importances = rf.feature_importances_
idx = np.argsort(importances)[::-1][:15]
labels = [f.replace("num__", "").replace("cat__", "") for f in feat_names[idx]]

plt.figure(figsize=(9, 5.5))
sns.barplot(x=importances[idx], y=labels, palette="viridis")
plt.title("Top 15 Feature Importances (Multi-Class Random Forest)")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig(ARTIFACT_DIR / "rf_multiclass_feature_importance.png", dpi=150)
plt.show()
plt.close()

joblib.dump(preprocessor, ARTIFACT_DIR / "preprocessor.joblib")
joblib.dump(rf, ARTIFACT_DIR / "random_forest_multiclass.joblib")
joblib.dump(le, ARTIFACT_DIR / "attack_cat_encoder.joblib")
(ARTIFACT_DIR / "metrics_multiclass.json").write_text(json.dumps(metrics, indent=2))
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix
import xgboost as xgb

df = pd.read_csv("UNSW_NB15_Dataset.csv")
X = df.drop(columns=["attack_cat", "label"])
y = df["label"]

for col in ["proto", "service", "state"]:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = xgb.XGBClassifier()
model.load_model("xgboost_unsw_nb15.json")

y_pred = model.predict(X_test)
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=["Normal", "Attack"],
    yticklabels=["Normal", "Attack"]
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("XGBoost Confusion Matrix (UNSW-NB15)")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

importances = pd.Series(model.feature_importances_, index=X.columns)
top_15 = importances.sort_values(ascending=True).tail(15)

plt.figure(figsize=(8, 6))
top_15.plot(kind="barh", color="teal")
plt.xlabel("Importance Score")
plt.title("Top 15 Most Important Features for Intrusion Detection")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.show()
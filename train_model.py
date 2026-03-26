import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

df = pd.read_csv("Mall_Customers.csv")
print("✅ Dataset loaded!")

def classify_customer(row):
    income = row["Annual Income (k$)"]
    spend  = row["Spending Score (1-100)"]
    if income >= 70 and spend >= 60:
        return "High-Value"
    elif income <= 40 and spend <= 40:
        return "Churn Risk"
    elif spend >= 60:
        return "Loyal"
    elif income >= 60 and spend <= 40:
        return "Low Spender"
    else:
        return "New Customer"

df["Category"] = df.apply(classify_customer, axis=1)
print("✅ Categories created!")
print(df["Category"].value_counts())

le = LabelEncoder()
df["Gender"] = le.fit_transform(df["Gender"])

X = df[["Gender", "Age", "Annual Income (k$)", "Spending Score (1-100)"]]
y = df["Category"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
print(f"\n✅ Train: {len(X_train)} rows, Test: {len(X_test)} rows")

models = {
    "Decision Tree":  DecisionTreeClassifier(random_state=42),
    "Random Forest":  RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM":            SVC(kernel="rbf", random_state=42)
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"\n📊 {name} → Accuracy: {acc*100:.2f}%")
    print(classification_report(y_test, y_pred))

best_name  = max(results, key=results.get)
best_model = models[best_name]
joblib.dump(best_model, "customer_model.pkl")
print(f"\n✅ Best model saved → {best_name}")
print("✅ File created    → customer_model.pkl")

y_pred_best = best_model.predict(X_test)
cm = confusion_matrix(y_test, y_pred_best, labels=best_model.classes_)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=best_model.classes_,
            yticklabels=best_model.classes_)
plt.title(f"Confusion Matrix — {best_name}")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
print("✅ Chart saved    → confusion_matrix.png")

import pandas as pd

df = pd.read_csv("data/data.csv")
print(df.shape)
print(df["default"].value_counts())
print(df["default"].value_counts(normalize=True))

baseline_accuracy = (df["default"] == 0).mean()
print(f'baseline accuracy (always predict: "no default"): {baseline_accuracy:.3f}')

from sklearn.model_selection import train_test_split

FEATURES = [
    "credit_score", "annual_income", "loan_amount", "dti", "ltv", "employment_years", "has_bankruptcy", "num_late_payments_2y",
]

X = df[FEATURES]
y = df["default"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(y_train.value_counts(normalize=True))
print(y_test.value_counts(normalize=True))

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(X_train_scaled[:3])

from sklearn.linear_model import LogisticRegression

model = LogisticRegression(class_weight="balanced", max_iter=1000)
model.fit(X_train_scaled, y_train)

predictions = model.predict(X_test_scaled)

from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

accuracy = accuracy_score(y_test, predictions)
print(f'accuracy: {accuracy:.3f}')

proba = model.predict_proba(X_test_scaled)[:,1]
auc = roc_auc_score(y_test, proba)
print(f'AUC: {auc:.3f}')

print(classification_report(y_test, predictions, target_names=["no default", "yes default"]))

from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, predictions, labels=model.classes_)
print("Confusion matrix:", ["no_default", "default"])
print(cm)

from visualize import plot_confusion_matrix
plot_confusion_matrix(cm, ["no_default", "default"])

from visualize import plot_roc_curve
plot_roc_curve(y_test, proba, auc)

coefficient = model.coef_[0]

for feature, coef in zip(FEATURES, coefficient):
    print(f'{feature}: {coef:+.3f}')

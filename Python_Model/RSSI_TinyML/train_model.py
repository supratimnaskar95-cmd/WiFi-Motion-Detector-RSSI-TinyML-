import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import LeaveOneOut, cross_val_score

# Dataset load
df = pd.read_csv("motion_dataset.csv")

features = [
    "average_change",
    "max_change",
    "high_change_count",
    "very_high_count",
    "burst_count"
]

X = df[features]
y = df["label"]

# Model
model = DecisionTreeClassifier(
    max_depth=3,
    random_state=42
)

# Leave-One-Out Validation
loo = LeaveOneOut()

scores = cross_val_score(
    model,
    X,
    y,
    cv=loo
)

print("================================")
print("       MODEL VALIDATION")
print("================================")

print("Total samples:", len(df))
print("Correct predictions:", scores.sum())
print("Wrong predictions:", len(scores) - scores.sum())

print(
    "Validation Accuracy:",
    round(scores.mean() * 100, 2),
    "%"
)

print("================================")

# Train final model using all data
model.fit(X, y)
from sklearn.tree import export_text

print("\n==============================")
print("DECISION TREE RULES")
print("==============================")

rules = export_text(model, feature_names=features)
print(rules)

print("\nFinal model trained successfully!")
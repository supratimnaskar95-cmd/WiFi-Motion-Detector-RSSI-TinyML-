import pandas as pd
from sklearn.tree import DecisionTreeClassifier

# =========================
# LOAD DATASET
# =========================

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


# =========================
# TRAIN MODEL
# =========================

model = DecisionTreeClassifier(
    max_depth=3,
    random_state=42
)

model.fit(X, y)

print("================================")
print("       MODEL READY")
print("================================")


# =========================
# FEATURE CALCULATION
# =========================

def make_features(changes):

    high_count = sum(1 for x in changes if x > 3)

    very_high_count = sum(1 for x in changes if x > 5)

    average = sum(changes) / len(changes)

    maximum = max(changes)

    burst_count = 0

    for i in range(1, len(changes)):

        if changes[i] > 3 and changes[i-1] > 3:
            burst_count += 1

    return [[
        average,
        maximum,
        high_count,
        very_high_count,
        burst_count
    ]]


# =========================
# TEST FUNCTION
# =========================

def test_sample(changes):

    X_test = make_features(changes)

    prediction = model.predict(X_test)[0]

    print("\n----------------------------")
    print("CHANGE DATA:")
    print(changes)

    print("\nPrediction:", prediction)

    print("----------------------------")


# =========================
# PUT NEW TEST DATA HERE
# =========================

test_sample([
    1,1,1,2,1,0,1,1,2,1,
    0,1,1,2,1,1,0,1,2,1
])


test_sample([
    1,5,7,2,8,6,1,9,2,7,
    8,1,6,10,2,8,1,7,9,2
])
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn import metrics

data = {
    "age": [25, 40, 35, 50, 28],
    "sex": ["M", "F", "M", "F", "M"],
    "income": [30000, 50000, 45000, 60000, 32000],
    "loan_status": [1, 0, 1, 1, 0],
    "zip_code": [10101, 10102, 10101, 10103, 10102]
}

df = pd.DataFrame(data)

features = ["age", "income", "zip_code"]
X = df[features]
y = df["loan_status"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

model = LogisticRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = metrics.accuracy_score(y_test, y_pred)

print("Predictions:", y_pred)
print("Accuracy:", accuracy)
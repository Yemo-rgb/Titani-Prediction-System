# ==========================
# Titanic Survival Prediction - Part A
# ==========================

# 1️⃣ Import libraries
import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

print("STARTING SCRIPT")

# 2️⃣ Load dataset
df = pd.read_csv("train.csv")  # make sure train.csv is in the same folder
print("DATASET LOADED")
print(df.head())

# 3️⃣ Select features (5 inputs + target)
df = df[['Pclass', 'Sex', 'Age', 'Fare', 'Embarked', 'Survived']]
print("\nSelected features:")
print(df.head())

# 4️⃣ Handle missing values
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# 5️⃣ Encode categorical variables
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df['Embarked'] = df['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})

# 6️⃣ Split into input and target
X = df.drop('Survived', axis=1)
y = df['Survived']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 7️⃣ Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 8️⃣ Train Logistic Regression model
model = LogisticRegression()
model.fit(X_train, y_train)
print("\nMODEL TRAINED SUCCESSFULLY")

# 9️⃣ Evaluate model
y_pred = model.predict(X_test)
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# 🔟 Save model + scaler
with open("titanic_survival_model.pkl", "wb") as f:
    pickle.dump((model, scaler), f)
print("MODEL SAVED AS titanic_survival_model.pkl")

# 1️⃣1️⃣ Test reload (optional)
with open("titanic_survival_model.pkl", "rb") as f:
    loaded_model, loaded_scaler = pickle.load(f)

# Test prediction with an example passenger
sample_passenger = [[3, 0, 22, 7.25, 0]]  # Pclass, Sex, Age, Fare, Embarked
sample_passenger_scaled = loaded_scaler.transform(sample_passenger)
prediction = loaded_model.predict(sample_passenger_scaled)
print("\nTest prediction for sample passenger:", prediction)
# 0 = Did Not Survive, 1 = Survived

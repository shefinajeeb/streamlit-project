import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("diabetes.csv")

st.title("Diabetes Prediction App (KNN Model)")

st.write("This app uses **K-Nearest Neighbors (KNN)** to predict if a person has diabetes.")

# Show dataset preview
if st.checkbox("Show Dataset Preview"):
    st.dataframe(df.head())

# Split data
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Sidebar - select number of neighbors
st.sidebar.header("KNN Settings")
k = st.sidebar.slider("Number of Neighbors (K)", 1, 20, 5)

# Train model
model = KNeighborsClassifier(n_neighbors=k)
model.fit(X_train, y_train)

# Model Accuracy
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
st.write(f"Model Accuracy with K={k}: **{acc:.2f}**")

# Sidebar for user input
st.sidebar.header("Enter Patient Data")

def user_input():
    pregnancies = st.sidebar.number_input("Pregnancies", 0, 20, 1)
    glucose = st.sidebar.slider("Glucose", 0, 200, 120)
    bp = st.sidebar.slider("Blood Pressure", 0, 122, 70)
    skin = st.sidebar.slider("Skin Thickness", 0, 99, 20)
    insulin = st.sidebar.slider("Insulin", 0, 846, 79)
    bmi = st.sidebar.slider("BMI", 0.0, 67.1, 20.0)
    dpf = st.sidebar.slider("Diabetes Pedigree Function", 0.0, 2.5, 0.5)
    age = st.sidebar.slider("Age", 21, 100, 30)

    data = {
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": bp,
        "SkinThickness": skin,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": dpf,
        "Age": age
    }
    return pd.DataFrame(data, index=[0])

user_data = user_input()

st.subheader("Patient Data")
st.write(user_data)

# Prediction
prediction = model.predict(user_data)
prediction_proba = model.predict_proba(user_data)

st.subheader("Prediction Result")
st.write("🩺 Diabetic" if prediction[0] == 1 else "✅ Not Diabetic")

st.subheader("Prediction Probability")
st.write(prediction_proba)

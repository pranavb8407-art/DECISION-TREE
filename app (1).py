import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

st.set_page_config(page_title="Diabetes Classification", page_icon="🩺", layout="wide")

st.title("🩺 Diabetes Classification Using Decision Tree")
st.caption("Educational demonstration only — not for medical diagnosis or treatment.")

st.markdown("""
This app trains a **Decision Tree Classifier** using the uploaded educational dataset.
The target column must be named `Outcome` (`0` = No Diabetes, `1` = Diabetes).
""")

uploaded_file = st.file_uploader("Upload diabetes_classification_100_records.csv", type=["csv"])

if uploaded_file is None:
    st.info("Upload the CSV dataset to start. The notebook ZIP contains the exercise notebook, but not the CSV dataset.")
    st.stop()

try:
    df = pd.read_csv(uploaded_file)
except Exception as exc:
    st.error(f"Could not read the CSV file: {exc}")
    st.stop()

required_columns = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"
]
missing_columns = [col for col in required_columns if col not in df.columns]

if missing_columns:
    st.error("Missing required columns: " + ", ".join(missing_columns))
    st.stop()

df = df[required_columns].copy()
for col in required_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

if df.isnull().any().any():
    st.error("The dataset contains missing or non-numeric values in required columns. Please clean the CSV and upload it again.")
    st.stop()

if not set(df["Outcome"].unique()).issubset({0, 1}):
    st.error("The Outcome column must contain only 0 and 1.")
    st.stop()

if df["Outcome"].nunique() < 2:
    st.error("The Outcome column must contain both classes (0 and 1) to train the classifier.")
    st.stop()

st.subheader("1. Dataset Overview")
c1, c2, c3 = st.columns(3)
c1.metric("Records", len(df))
c2.metric("Features", len(required_columns) - 1)
c3.metric("Duplicate rows", int(df.duplicated().sum()))

with st.expander("View dataset"):
    st.dataframe(df, use_container_width=True)
    st.write("Dataset shape:", df.shape)
    st.write("Missing values:")
    st.dataframe(df.isnull().sum().rename("Missing values"))

st.subheader("2. Outcome Distribution")
fig, ax = plt.subplots()
sns.countplot(data=df, x="Outcome", ax=ax)
ax.set_title("Diabetes Class Distribution")
ax.set_xlabel("Outcome (0 = No Diabetes, 1 = Diabetes)")
ax.set_ylabel("Count")
st.pyplot(fig)
plt.close(fig)

st.subheader("3. Correlation Heatmap")
fig, ax = plt.subplots(figsize=(10, 7))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", ax=ax)
ax.set_title("Correlation Heatmap")
st.pyplot(fig)
plt.close(fig)

X = df.drop(columns=["Outcome"])
y = df["Outcome"]

if y.value_counts().min() < 2:
    st.error("Each Outcome class needs at least two records for a stratified train/test split.")
    st.stop()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = DecisionTreeClassifier(criterion="gini", max_depth=4, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

st.subheader("4. Model Evaluation")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.2%}")
m2.metric("Precision", f"{precision_score(y_test, y_pred, zero_division=0):.2%}")
m3.metric("Recall", f"{recall_score(y_test, y_pred, zero_division=0):.2%}")
m4.metric("F1-score", f"{f1_score(y_test, y_pred, zero_division=0):.2%}")

with st.expander("View actual vs predicted results"):
    results_df = pd.DataFrame({"Actual": y_test, "Predicted": y_pred}, index=y_test.index)
    st.dataframe(results_df, use_container_width=True)

with st.expander("Classification report"):
    report = classification_report(
        y_test, y_pred, target_names=["No Diabetes", "Diabetes"], zero_division=0,
        output_dict=True
    )
    st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True)

st.subheader("5. Confusion Matrix")
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
fig, ax = plt.subplots()
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues", ax=ax,
    xticklabels=["No Diabetes", "Diabetes"],
    yticklabels=["No Diabetes", "Diabetes"]
)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title("Confusion Matrix")
st.pyplot(fig)
plt.close(fig)

st.subheader("6. Decision Tree Visualization")
fig, ax = plt.subplots(figsize=(18, 9))
plot_tree(
    model, feature_names=X.columns.tolist(),
    class_names=["No Diabetes", "Diabetes"], filled=True, rounded=True, ax=ax
)
st.pyplot(fig)
plt.close(fig)

st.subheader("7. Predict a Sample Patient")
st.write("Enter the measurements below. This prediction is a classroom model demonstration only.")
defaults = {
    "Pregnancies": 2, "Glucose": 125, "BloodPressure": 74,
    "SkinThickness": 25, "Insulin": 90, "BMI": 28.5,
    "DiabetesPedigreeFunction": 0.35, "Age": 35
}

with st.form("prediction_form"):
    values = {}
    cols = st.columns(4)
    for i, (feature, default) in enumerate(defaults.items()):
        with cols[i % 4]:
            values[feature] = st.number_input(
                feature, value=float(default), step=0.1 if isinstance(default, float) else 1.0
            )
    submitted = st.form_submit_button("Predict")

if submitted:
    patient = pd.DataFrame([values], columns=X.columns)
    prediction = int(model.predict(patient)[0])
    if prediction == 1:
        st.warning("Model prediction: Diabetes (class 1)")
    else:
        st.success("Model prediction: No Diabetes (class 0)")
    st.caption("This output is not a diagnosis. Consult a qualified healthcare professional for medical advice.")

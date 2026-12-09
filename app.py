import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# Page Title
st.set_page_config(page_title="Salary Predictor ML App", page_icon="💼")
st.title("💼 End-to-End Salary Prediction Pipeline")
st.write("Preprocessing $\rightarrow$ Training $\rightarrow$ Testing $\rightarrow$ Deployment")

# ==========================================
# 1. DATA LOADING & PREPROCESSING
# ==========================================
st.header("1. Dataset & Preprocessing")

# Dataset creation (same as Lab Manual)
xs = [1.1,1.3,1.5,2,2.2,2.9,3,3.2,3.2,3.7,3.9,4,4,4.1,4.5,4.9,5.1,5.3,5.9,6,6.8,7.1,7.9,8.2,8.7,9,9.5,9.6,10.3,10.5]
ys = [39343,46205,37731,43525,39891,56642,60150,54445,64445,57189,63218,55794,56957,57081,61111,67938,66029,83088,81363,93940,91738,98273,101302,113812,109431,105582,116969,112635,122391,121872]
df = pd.DataFrame({'YearsExperience': xs, 'Salary': ys})

# Preprocessing: Clean duplicates & missing values
df = df.drop_duplicates()
df = df.fillna(df.mean(numeric_only=True))

if st.checkbox("Show Raw Dataset (First 5 Rows)"):
    st.dataframe(df.head())

# Feature (X) and Target (Y)
X = df[['YearsExperience']].values
y = df['Salary'].values

# ==========================================
# 2. TRAIN-TEST SPLIT & MODEL TRAINING
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=2)

model = LinearRegression()
model.fit(X_train, y_train)

# ==========================================
# 3. MODEL EVALUATION (TESTING)
# ==========================================
st.header("2. Model Evaluation (Test Data)")
y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

col1, col2 = st.columns(2)
col1.metric("R² Accuracy Score", f"{r2:.2f}")
col2.metric("RMSE Error", f"${rmse:,.2f}")

# Regression Plot
fig, ax = plt.subplots()
ax.scatter(X_test, y_test, color='red', label='Actual Salary')
ax.plot(X_test, y_pred, color='blue', label='Regression Line')
ax.set_xlabel('Years of Experience')
ax.set_ylabel('Salary ($)')
ax.set_title('Salary vs Experience (Test Set)')
ax.legend()
st.pyplot(fig)

# ==========================================
# 4. LIVE PREDICTION (DEPLOYMENT UI)
# ==========================================
st.header("3. Predict Salary for New Employee")
exp = st.slider("Select Years of Experience:", min_value=0.0, max_value=20.0, value=5.0, step=0.5)

if st.button("Predict Salary"):
    predicted_salary = model.predict(np.array([[exp]]))[0]
    st.success(f"Estimated Salary for {exp} years experience: **${predicted_salary:,.2f}**")
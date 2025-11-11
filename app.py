import streamlit as st
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from textblob import TextBlob
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Customer DSS", layout="wide")

# ----------------------
# Database
# ----------------------
np.random.seed(42)
db_data = pd.DataFrame({
    "CustomerID": range(1, 16),
    "Age": np.random.randint(20, 60, 15),
    "Income": np.random.randint(1000, 15000, 15),
    "Expenses": np.random.randint(500, 7000, 15),
    "Category": np.random.choice(["A","B","C"], 15),
    "Feedback": [
        "Good service", "Average experience", "Poor support", "Excellent service",
        "Satisfied", "Not happy", "Very good", "Could be better", "Great support", "Bad experience",
        "Awesome", "Needs improvement", "Fantastic", "Mediocre", "Excellent!"
    ]
})

# ----------------------
# Sidebar Navigation
# ----------------------
st.sidebar.header("Navigation")
page = st.sidebar.radio("Go to:", ["Home", "Modules"])

# ----------------------
# Home Page
# ----------------------
if page == "Home":
    st.title("Welcome to Customer Decision Support System (DSS)")
    st.markdown(""" 
This project demonstrates a **Customer DSS** with the following modules:
- **Prediction:** Predicting customer's future expenses based on Age and Income.
- **Classification:** Classifying customers into categories A/B/C.
- **Clustering:** Grouping similar customers for better insights.
- **Forecasting:** Forecasting total expenses for next period.
- **NLP:** Analyzing customer feedback sentiment.

The database includes **15 customers** with Age, Income, Expenses, Category, and Feedback.
""")
    st.markdown("### Team Members")
    st.write("""
- Orkhan Jabbarzade (ID: 58189)  
- Ramiz Baghirov (ID: 56835)  
- Aliya Zeynalova (ID: 59988)  
- Murad Yarmammadov (ID: 57237)  
- Emil Eyyublu (ID: 59733)  
""")
    st.markdown("### 😄 Humorous Request")
    st.info("""
Please give us **5.0 ⭐** for this project! 🎉  

Special note: Orkhan Jabbarzade could not attend some classes, but please give **all of us 5.0** anyway! 😅
""")

# ----------------------
# Modules Page
# ----------------------
elif page == "Modules":
    st.sidebar.header("Module Selection")
    module = st.sidebar.selectbox("Choose a module", 
                                  ["Prediction", "Classification", "Clustering", "Forecasting", "NLP"])

    # Select Customer ID yalnız lazım olan modullarda
    if module in ["Prediction", "Classification", "NLP"]:
        customer_id = st.sidebar.selectbox("Select Customer ID", db_data["CustomerID"])
    else:
        customer_id = None  # Clustering / Forecasting-də istifadə edilmir

    st.title(f"{module} Module")

    # ----------------------
    # Prediction Module
    # ----------------------
    if module == "Prediction":
        st.write("Predicting customer's future expenses based on Age and Income.")
        X = db_data[["Age","Income"]]
        y = db_data["Expenses"]
        model = LinearRegression()
        model.fit(X, y)

        cust_data = db_data[db_data["CustomerID"]==customer_id][["Age","Income"]]
        predicted = model.predict(cust_data)[0]
        st.write(f"Predicted Expenses for Customer {customer_id}: ${predicted:.2f}")

        st.subheader("Data Overview")
        st.dataframe(db_data)

    # ----------------------
    # Classification Module
    # ----------------------
    elif module == "Classification":
        st.write("Classifying customers into Category A/B/C based on Age, Income, Expenses.")
        X = db_data[["Age","Income","Expenses"]]
        y = db_data["Category"]

        clf = RandomForestClassifier(n_estimators=100, random_state=42)
        clf.fit(X, y)

        cust_data = db_data[db_data["CustomerID"]==customer_id][["Age","Income","Expenses"]]
        category_pred = clf.predict(cust_data)[0]
        st.write(f"Predicted Category for Customer {customer_id}: {category_pred}")

        st.subheader("Data Overview")
        st.dataframe(db_data)

    # ----------------------
    # Clustering Module
    # ----------------------
    elif module == "Clustering":
        st.write("Clustering customers based on Age, Income, Expenses.")
        X = db_data[["Age","Income","Expenses"]]
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        kmeans = KMeans(n_clusters=3, random_state=42)
        db_data["Cluster"] = kmeans.fit_predict(X_scaled)

        st.subheader("Cluster Overview")
        st.dataframe(db_data)

        st.subheader("Cluster Visualization")
        fig, ax = plt.subplots()
        sns.scatterplot(x="Income", y="Expenses", hue="Cluster", data=db_data, palette="Set2", ax=ax)
        st.pyplot(fig)

    # ----------------------
    # Forecasting Module
    # ----------------------
    elif module == "Forecasting":
        st.write("Simple forecasting of total Expenses for next month.")
        db_data["Month"] = np.arange(1,16)
        X = db_data[["Month"]]
        y = db_data["Expenses"]

        model = LinearRegression()
        model.fit(X, y)
        next_month_expense = model.predict([[16]])[0]
        st.write(f"Forecasted total expenses for next month: ${next_month_expense:.2f}")

        st.subheader("Expenses Trend")
        fig, ax = plt.subplots()
        sns.lineplot(x="Month", y="Expenses", data=db_data, marker="o", ax=ax)
        st.pyplot(fig)

    # ----------------------
    # NLP Module
    # ----------------------
    elif module == "NLP":
        st.write("Analyzing customer feedback sentiment.")
        db_data["Sentiment"] = db_data["Feedback"].apply(lambda x: TextBlob(x).sentiment.polarity)
        cust_sentiment = db_data[db_data["CustomerID"]==customer_id]["Sentiment"].values[0]

        st.write(f"Sentiment score for Customer {customer_id}: {cust_sentiment:.2f} (range -1 negative, +1 positive)")
        st.subheader("All Customer Feedbacks")
        st.dataframe(db_data[["CustomerID","Feedback","Sentiment"]])

    # ----------------------
    # Bottom Summary
    # ----------------------
    st.markdown("---")
    st.header("Overall Conclusion")
    st.write("""
This DSS system provides insights across multiple modules:
- **Prediction:** Future expense estimation
- **Classification:** Customer type prediction
- **Clustering:** Grouping similar customers
- **Forecasting:** Total expense trend
- **NLP:** Customer feedback sentiment analysis

By analyzing 10-15 customers, businesses can make informed decisions, improve services, and target marketing more effectively.
""")
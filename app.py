import streamlit as st
import joblib
import plotly.express as px

# Load model and vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Page settings
st.set_page_config(
    page_title="SMS Spam Detection",
    page_icon="📩",
    layout="wide"
)

# Header
st.title("📩 SMS Spam Detection Dashboard")
st.markdown("### NLP & Machine Learning Based Spam Classifier")

# Text input
message = st.text_area(
    "Enter SMS Message",
    height=150,
    placeholder="Type your SMS message here..."
)

# Detect button
if st.button("🔍 Detect Spam"):

    if message.strip() == "":
        st.warning("Please enter a message.")
    else:
        vec = vectorizer.transform([message])

        prediction = model.predict(vec)[0]
        probability = model.predict_proba(vec)[0]

        if prediction == 1:
            st.error("🚨 SPAM MESSAGE")
            confidence = probability[1] * 100
        else:
            st.success("✅ HAM (Safe Message)")
            confidence = probability[0] * 100

        st.subheader("Confidence Score")
        st.progress(int(confidence))
        st.write(f"{confidence:.2f}%")

# Dashboard Cards
st.markdown("---")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Model Accuracy", "97%")

with col2:
    st.metric("Total Messages", "5572")

with col3:
    st.metric("Spam Messages", "747")

# Chart
st.markdown("## 📊 Spam Distribution")

fig = px.pie(
    values=[4825, 747],
    names=["Ham", "Spam"],
    hole=0.4,
    title="Dataset Distribution"
)

st.plotly_chart(fig, width="stretch")

#streamlit run app.py
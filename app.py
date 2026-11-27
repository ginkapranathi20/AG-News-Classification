import streamlit as st
import joblib

# Load the saved model and vectorizer
model = joblib.load("news_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

# App title
st.title("AG News Classification")

st.write("Enter a news article to predict its category.")

# Text input
news = st.text_area("Enter News Article")

# Prediction button
if st.button("Predict"):
    if news:
        news_vector = tfidf.transform([news.lower()])
        prediction = model.predict(news_vector)

        st.success("Predicted Category: " + prediction[0])
    else:
        st.warning("Please enter some news text.")
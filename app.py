import streamlit as st
import pickle
from preprocess import clean_text

model = pickle.load(open("model/sentiment_model.pkl", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))

st.title("Hindi Movie Review Sentiment Analyzer")

review = st.text_area("Enter Hindi Movie Review")

if st.button("Analyze Sentiment"):

    clean = clean_text(review)

    vec = vectorizer.transform([clean])

    prediction = model.predict(vec)[0]

    if prediction == "positive":
        st.success("Positive Review 😊")
    else:
        st.error("Negative Review 😠")
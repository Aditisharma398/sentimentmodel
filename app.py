import streamlit as st
import pickle
from preprocess import clean_text

st.title("Sentiment Analyzer 💬")

try:
    model = pickle.load(open("model.pkl", "rb"))
    vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
except:
    st.error("Model files not found. Run model.py first.")
    st.stop()

text = st.text_area("Enter your text:")


if st.button("Analyze"):
    if text.strip() == "":
        st.warning("Please enter some text")
    else:
        cleaned_text = clean_text(text)   # ✅ ADD THIS LINE

        data = vectorizer.transform([cleaned_text])  # ✅ use cleaned text
        result = model.predict(data)

    

        if result[0] == "positive":
            st.success("Positive 😊")
        elif result[0] == "negative":
            st.error("Negative 😡")
        else:
            st.info("Neutral 😐")
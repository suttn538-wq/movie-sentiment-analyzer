
import streamlit as st
from transformers import pipeline

st.set_page_config(page_title="Movie Sentiment Analyzer")

st.title("🎬 Movie Review Sentiment Analyzer")

st.write(
    "Enter a movie review below and let AI determine "
    "whether the review is positive or negative."
)

@st.cache_resource
def load_model():
    return pipeline(
        "sentiment-analysis",
        model="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
    )

analyzer = load_model()

review = st.text_area("Enter your movie review:")

if st.button("Analyze Review"):

    if review.strip() == "":
        st.warning("Please enter a movie review.")

    else:
        result = analyzer(review[:512])[0]

        sentiment = result["label"]
        confidence = result["score"] * 100

        st.subheader("Analysis Results")

        if sentiment == "POSITIVE":
            st.success("This review is Positive!")
        else:
            st.error("This review is Negative!")

        st.write(f"Confidence: {confidence:.2f}%")

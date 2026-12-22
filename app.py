import streamlit as st
import joblib
import pandas as pd


# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="AI News Aggregator",
    page_icon="📰",
    layout="wide"
)


# -----------------------------
# Load Model and TF-IDF
# -----------------------------
@st.cache_resource
def load_model():

    model = joblib.load("news_model.pkl")
    tfidf = joblib.load("tfidf.pkl")

    return model, tfidf


model, tfidf = load_model()


# -----------------------------
# Title
# -----------------------------
st.title("📰 AI News Aggregator")
st.write(
    "Enter a news article and the AI model will classify it "
    "into World, Sports, Business, or Sci/Tech category."
)


# -----------------------------
# Category Mapping
# -----------------------------
category_mapping = {
    1: "🌎 World",
    2: "⚽ Sports",
    3: "💼 Business",
    4: "💻 Sci/Tech"
}


# -----------------------------
# User Input
# -----------------------------
st.subheader("Enter News Article")

news_text = st.text_area(
    "Paste your news here:",
    height=200,
    placeholder="Example: Apple launches a new AI-powered device..."
)


# -----------------------------
# Prediction
# -----------------------------
if st.button("🔍 Classify News"):

    if news_text.strip() == "":
        st.warning("Please enter some news text.")

    else:

        # Convert text into TF-IDF
        transformed_text = tfidf.transform([news_text])

        # Prediction
        prediction = model.predict(transformed_text)[0]


        # Display Category
        st.success(
            f"Predicted Category: {category_mapping[prediction]}"
        )


        # Confidence Score
        if hasattr(model, "predict_proba"):

            probability = model.predict_proba(transformed_text)

            confidence = probability.max() * 100

            st.metric(
                "Confidence Score",
                f"{confidence:.2f}%"
            )


            # Probability Table
            prob_df = pd.DataFrame(
                {
                    "Category": [
                        "World",
                        "Sports",
                        "Business",
                        "Sci/Tech"
                    ],
                    "Probability (%)":
                    probability[0] * 100
                }
            )

            st.subheader("Prediction Probability")

            st.bar_chart(
                prob_df.set_index("Category")
            )


# -----------------------------
# Model Information
# -----------------------------
st.sidebar.title("🤖 Model Information")

st.sidebar.write(
    """
    **Algorithm:** Multinomial Naive Bayes

    **Feature Extraction:** TF-IDF Vectorization

    **Dataset:** AG News Dataset

    **Classes:**
    - World
    - Sports
    - Business
    - Sci/Tech
    """
)


# -----------------------------
# Footer
# -----------------------------
st.markdown("---")

st.write(
    "Developed using Python, Scikit-Learn and Streamlit"
)
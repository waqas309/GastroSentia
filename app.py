
import os
import re
import joblib
import streamlit as st
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from lime.lime_text import LimeTextExplainer
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_PATH = r"E:\SUKKUR IBA UNIVERSITY\5 SEMESTER\ML Theory\Project\GASTROSENTIA"

MODEL_PATH = os.path.join(
    PROJECT_PATH, "Models", "gastrosentia_models.joblib"
)

# load the trained models.
@st.cache_resource
def load_models():

    model_package = joblib.load(MODEL_PATH)

    tfidf = model_package["tfidf"]
    models = model_package["models"]

    return tfidf, models

# initialize the VADER sentiment analyzer and update its lexicon with custom words
vader = SentimentIntensityAnalyzer()
custom_lexicon = {
    "slow": -1.5,
    "delayed": -1.5,
    "unresponsive": -2.0,
    "attentive": 1.8,
    "courteous": 1.8,
    "overpriced": -2.0,
    "affordable": 1.5
}
vader.lexicon.update(custom_lexicon)

# aspect keywords for aspect-based sentiment analysis
aspect_keywords = {
    "Food": [
        "food", "taste", "flavor", "delicious", "biryani",
        "pizza", "burger", "chicken", "rice", "meat",
        "dessert", "menu", "dish", "meal", "fresh",
        "spicy", "salty", "sweet", "portion", "quality"
    ],

    "Service": [
        "service", "staff", "waiter", "waitress", "server",
        "manager", "employee", "friendly", "rude",
        "slow", "attitude", "customer service",
        "waiting", "delivery", "order"
    ],

    "Price": [
        "price", "expensive", "cheap", "cost", "bill",
        "value", "overpriced", "affordable", "money",
        "worth", "charged", "payment"
    ],

    "Ambience": [
        "ambience", "atmosphere", "environment", "decor",
        "interior", "music", "noise", "noisy", "quiet",
        "clean", "dirty", "comfortable", "seating",
        "lighting", "decoration"
    ],

    "Location": [
        "location", "parking", "address", "accessible",
        "nearby", "area", "place", "street",
        "distance", "traffic", "easy to find"
    ]
}
# aspect detection function
def detect_aspects(sentence):

    sentence = sentence.lower()
    detected_aspects = []

    for aspect, keywords in aspect_keywords.items():

        for keyword in keywords:

            pattern = r"\b" + re.escape(keyword) + r"\b"

            if re.search(pattern, sentence):
                detected_aspects.append(aspect)
                break

    return detected_aspects
# aspect-based sentiment analysis function
def get_sentiment(text):
    scores = vader.polarity_scores(text)
    compound = scores["compound"]
    if compound >= 0.05:
        return "Positive"
    elif compound <= -0.05:
        return "Negative"
    else:
        return "Neutral"

def analyze_aspect_sentiment(review):
    sentences = re.split(r'(?<=[.!?])\s+', str(review))
    aspect_results = {}
    for sentence in sentences:
        clauses = re.split(
            r'\b(?:but|however|whereas|although|though)\b',
            sentence,
            flags=re.IGNORECASE
        )
        for clause in clauses:
            detected_aspects = detect_aspects(clause)
            if not detected_aspects:
                continue
            sentiment = get_sentiment(clause)
            for aspect in detected_aspects:
                if aspect not in aspect_results:
                    aspect_results[aspect] = []
                aspect_results[aspect].append(sentiment)
    final_results = {}
    for aspect, sentiments in aspect_results.items():
        final_results[aspect] = max(
            set(sentiments),
            key=sentiments.count
        )
    return final_results
# Dashboard interface configuration
st.set_page_config(
    page_title="GastroSentia",
    page_icon="🍽️",
    layout="wide"
)
st.title("🍽️ GastroSentia")
st.subheader(
    "Explainable Consumer Sentiment and Aspect Analysis"
)

st.write(
    "Analyze restaurant reviews, predict overall sentiment, "
    "and understand customer opinions about different restaurant aspects."
)
# load models and set up LIME explainable AI
try:
    tfidf, models = load_models()
    lr_model = models["Logistic Regression"]
    # LIME Explainable AI
    class_names = list(lr_model.classes_)
    explainer = LimeTextExplainer(
        class_names=class_names,
        random_state=42
    )
    def predict_probabilities(texts):
        text_vectors = tfidf.transform(texts)
        return lr_model.predict_proba(text_vectors)
    st.success("Trained models loaded successfully!")
    st.subheader("Available Machine Learning Models")

    for model_name in models:
        st.write("✓", model_name)

    st.info(
        "Our primary sentiment prediction model is Logistic Regression."
    )

except Exception as e:

    st.error("Unable to load the trained models.")
    st.exception(e)
    st.stop()

# restaurant review sentiment analysis interface
st.divider()
st.header("Restaurant Review Sentiment Analysis")
st.write(
    "Enter a restaurant review below to predict its overall sentiment."
)

review_text = st.text_area(
    "Enter your restaurant review:",
    placeholder="Example: The food was delicious, but the service was slow.",
    height=150
)

if st.button("Analyze Review", type="primary"):
    if review_text.strip():
        # Overall sentiment prediction
        review_vector = tfidf.transform([review_text])
        prediction = lr_model.predict(review_vector)[0]
        probabilities = lr_model.predict_proba(review_vector)[0]
        st.subheader("Overall Sentiment Prediction")
        if prediction == "Positive":
            st.success(f"Sentiment: {prediction}")
        elif prediction == "Negative":
            st.error(f"Sentiment: {prediction}")
        else:
            st.info(f"Sentiment: {prediction}")

        # Display probabilities
        st.subheader("Sentiment Probabilities")

        for sentiment, probability in zip(
            lr_model.classes_, probabilities
        ):
            st.write(f"{sentiment}: {probability:.2%}")
            st.progress(float(probability))

        # Aspect-based analysis
        st.divider()
        st.subheader("Aspect-Based Sentiment Analysis")

        aspect_results = analyze_aspect_sentiment(review_text)

        if aspect_results:
            for aspect, sentiment in aspect_results.items():

                if sentiment == "Positive":
                    st.success(f"{aspect}: {sentiment}")
                elif sentiment == "Negative":
                    st.error(f"{aspect}: {sentiment}")
                else:
                    st.info(f"{aspect}: {sentiment}")
        else:
            st.warning("No restaurant aspects detected in this review.")

        # LIME Explainable AI
        st.divider()
        st.subheader("Explainable AI — LIME")

        with st.spinner("Generating explanation..."):

            predicted_index = list(lr_model.classes_).index(prediction)

            explanation = explainer.explain_instance(
                review_text,
                predict_probabilities,
                num_features=10,
                labels=[predicted_index]
            )

            
            lime_results = explanation.as_list(
                label=predicted_index
            )

            lime_df = pd.DataFrame(
                lime_results,
                columns=["Word", "Influence Weight"]
            )

            lime_df["Influence"] = lime_df["Influence Weight"].apply(
                lambda weight: (
                    "Supports prediction"
                    if weight > 0
                    else "Opposes prediction"
                )
            )

            st.write(
                f"LIME explains why the model predicted **{prediction}**."
            )

            # LIME word influence chart
            st.markdown("#### Word Influence Visualization")

            fig, ax = plt.subplots(figsize=(6, 3))

            colors = [
                "green" if weight > 0 else "red"
                for weight in lime_df["Influence Weight"]
            ]

            ax.barh(
                lime_df["Word"],
                lime_df["Influence Weight"],
                color=colors
            )

            ax.axvline(x=0, color="black", linewidth=0.8)

            ax.set_xlabel("Influence Weight")
            ax.set_ylabel("Words")
            ax.set_title(f"Words Influencing {prediction} Prediction")

            ax.invert_yaxis()

            plt.tight_layout()

            st.pyplot(fig)

            plt.close(fig)


    else:
        st.warning("Please enter a restaurant review.")


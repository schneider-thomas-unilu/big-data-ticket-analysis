import sys
import os
from pathlib import Path

# Project root
PROJECT_DIR = Path(__file__).resolve().parent

# Add src to Python import path
SRC_DIR = PROJECT_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

import streamlit as st
import pandas as pd
import joblib

from models.customer_support_rag import (
    load_models as load_rag_models,
    build_knowledge_index,
    analyze_complaint
)


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Customer Support Intelligence",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Support Intelligence System")

st.markdown(
    """
    Analyse customer complaints using two approaches:
    **Traditional Machine Learning** and **LLM + RAG**.
    """
)


# ==================================================
# FILE PATHS
# ==================================================

RESULTS_DIR = PROJECT_DIR / "results"
TRAINING_DIR = PROJECT_DIR / "data" / "train_test"

CATEGORY_MODEL_PATH = RESULTS_DIR / "traditional_ml_classifier.joblib"
SENTIMENT_MODEL_PATH = RESULTS_DIR / "traditional_ml_sentiment.joblib"
URGENCY_MODEL_PATH = RESULTS_DIR / "traditional_ml_urgency.joblib"
ROUTING_MODEL_PATH = RESULTS_DIR / "traditional_ml_routing.joblib"
RESPONSE_MODEL_PATH = RESULTS_DIR / "traditional_ml_response.joblib"

RESPONSE_DATA_PATH = (
    TRAINING_DIR / "premade_response_training_labels.csv"
)


# ==================================================
# LOAD TRADITIONAL ML MODELS
# ==================================================

@st.cache_resource
def load_traditional_models():

    model_paths = {
        "category": CATEGORY_MODEL_PATH,
        "sentiment": SENTIMENT_MODEL_PATH,
        "urgency": URGENCY_MODEL_PATH,
        "routing": ROUTING_MODEL_PATH,
        "response": RESPONSE_MODEL_PATH
    }

    for name, path in model_paths.items():
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing {name} model: {path}"
            )

    models = {
        name: joblib.load(path)
        for name, path in model_paths.items()
    }

    if not os.path.exists(RESPONSE_DATA_PATH):
        raise FileNotFoundError(RESPONSE_DATA_PATH)

    response_data = pd.read_csv(RESPONSE_DATA_PATH)

    required_columns = [
        "Response category",
        "Premade response"
    ]

    for column in required_columns:
        if column not in response_data.columns:
            raise ValueError(
                f"Missing column in response CSV: {column}"
            )

    response_templates = (
        response_data
        .dropna(subset=required_columns)
        .drop_duplicates(subset=["Response category"])
        .set_index("Response category")["Premade response"]
        .to_dict()
    )

    return models, response_templates


# ==================================================
# LOAD RAG SYSTEM
# ==================================================

@st.cache_resource
def load_rag_system():

    llm = load_rag_models()
    index = build_knowledge_index()

    return llm, index


# ==================================================
# TRADITIONAL ML PREDICTION
# ==================================================

def predict_traditional_ml(complaint, models, templates):

    predictions = {}

    predictions["Product category"] = (
        models["category"].predict([complaint])[0]
    )

    predictions["Sentiment"] = (
        models["sentiment"].predict([complaint])[0]
    )

    predictions["Urgency"] = (
        models["urgency"].predict([complaint])[0]
    )

    predictions["Routing department"] = (
        models["routing"].predict([complaint])[0]
    )

    predictions["Response category"] = (
        models["response"].predict([complaint])[0]
    )

    response_category = predictions["Response category"]

    predictions["Customer response"] = templates.get(
        response_category,
        "Please contact your financial institution through "
        "its official support channels for assistance."
    )

    return predictions


# ==================================================
# DISPLAY CLASSIFICATION RESULTS
# ==================================================

def display_predictions(title, predictions):

    st.subheader(title)

    fields = [
        "Product category",
        "Sentiment",
        "Urgency",
        "Routing department",
        "Response category"
    ]

    for field in fields:

        st.markdown(f"**{field}**")

        st.info(str(predictions.get(field, "Not available")))


# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.title("Project Information")

st.sidebar.markdown(
    """
    **Dataset:** CFPB Consumer Complaint Database

    **Big Data:** Apache Spark

    **Traditional ML:** TF-IDF + Logistic Regression

    **LLM:** Phi-3 Mini

    **RAG:** LlamaIndex

    **Embeddings:** all-MiniLM-L6-v2
    """
)


# ==================================================
# COMPLAINT INPUT
# ==================================================

st.header("1. Customer Complaint")

complaint = st.text_area(
    "Enter the customer complaint:",
    height=180,
    placeholder=(
        "Describe the customer's financial complaint here..."
    )
)

analyse_button = st.button(
    "Analyse Complaint",
    type="primary",
    use_container_width=True
)


# ==================================================
# RUN BOTH SYSTEMS
# ==================================================

if analyse_button:

    if not complaint.strip():

        st.warning("Please enter a customer complaint.")

    else:

        st.markdown("---")

        st.header("2. Analysis Results")

        # ------------------------------------------
        # TRADITIONAL ML
        # ------------------------------------------

        ml_predictions = None

        try:

            with st.spinner("Running Traditional ML models..."):

                models, templates = load_traditional_models()

                ml_predictions = predict_traditional_ml(
                    complaint,
                    models,
                    templates
                )

        except Exception as error:

            st.error(
                f"Traditional ML error: {error}"
            )

        # ------------------------------------------
        # LLM + RAG
        # ------------------------------------------

        rag_predictions = None

        try:

            with st.spinner(
                "Loading Phi-3 and analysing with RAG..."
            ):

                llm, index = load_rag_system()

                rag_predictions = analyze_complaint(
                    complaint,
                    index,
                    llm
                )

        except Exception as error:

            st.error(
                f"LLM + RAG error: {error}"
            )

        # ------------------------------------------
        # DISPLAY BOTH MODELS
        # ------------------------------------------

        col1, col2 = st.columns(2)

        with col1:

            if ml_predictions:

                display_predictions(
                    "Traditional ML",
                    ml_predictions
                )

            else:

                st.error("Traditional ML analysis unavailable.")

        with col2:

            if rag_predictions:

                display_predictions(
                    "LLM + RAG (Phi-3 Mini)",
                    {
                        "Product category":
                            rag_predictions["product_category"],

                        "Sentiment":
                            rag_predictions["sentiment"],

                        "Urgency":
                            rag_predictions["urgency"],

                        "Routing department":
                            rag_predictions["routing_department"],

                        "Response category":
                            rag_predictions["response_category"]
                    }
                )

            else:

                st.error("LLM + RAG analysis unavailable.")

        # ------------------------------------------
        # RESPONSE COMPARISON
        # ------------------------------------------

        st.markdown("---")

        st.header("3. Generated Customer Responses")

        response_col1, response_col2 = st.columns(2)

        with response_col1:

            st.subheader("Traditional ML Response")

            if ml_predictions:

                st.write(
                    ml_predictions["Customer response"]
                )

            else:

                st.warning("Response unavailable.")

        with response_col2:

            st.subheader("LLM + RAG Response")

            if rag_predictions:

                st.write(
                    rag_predictions["customer_response"]
                )

            else:

                st.warning("Response unavailable.")

        st.caption(
            "Generated responses are suggestions and should "
            "be reviewed by a human support agent before use."
        )


# ==================================================
# FOOTER
# ==================================================

st.markdown("---")

st.caption(
    "Customer Support Intelligence System | "
    "Traditional ML vs. LLM + RAG"
)

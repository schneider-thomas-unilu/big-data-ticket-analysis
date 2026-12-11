
import os
import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

CATEGORY_MODEL_PATH = "results/traditional_ml_classifier.joblib"

SENTIMENT_DATA_PATH = "data/processed/sentiment_training_labels.csv"
URGENCY_DATA_PATH = "data/processed/urgency_training_labels.csv"
ROUTING_DATA_PATH = "data/processed/routing_training_labels.csv"
RESPONSE_DATA_PATH = "data/processed/premade_response_training_labels.csv"

SENTIMENT_MODEL_PATH = "results/traditional_ml_sentiment.joblib"
URGENCY_MODEL_PATH = "results/traditional_ml_urgency.joblib"
ROUTING_MODEL_PATH = "results/traditional_ml_routing.joblib"
RESPONSE_MODEL_PATH = "results/traditional_ml_response.joblib"

os.makedirs("results", exist_ok=True)


# --------------------------------------------------
# GENERIC CLASSIFIER TRAINING FUNCTION
# --------------------------------------------------

def train_text_classifier(
    csv_path,
    text_column,
    label_column,
    model_path,
    model_name,
    expected_labels
):
    print(f"\nLoading {model_name} training data...")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"File not found: {csv_path}")

    data = pd.read_csv(csv_path)

    if text_column not in data.columns or label_column not in data.columns:
        raise ValueError(
            f"{csv_path} must contain columns "
            f"'{text_column}' and '{label_column}'."
        )

    label_mapping = {
        label.casefold(): label for label in expected_labels
    }

    data[label_column] = (
        data[label_column]
        .fillna("")
        .astype(str)
        .str.strip()
        .map(lambda value: label_mapping.get(value.casefold(), ""))
    )

    data = data[
        data[text_column].notna()
        & (data[text_column].astype(str).str.strip() != "")
        & data[label_column].isin(expected_labels)
    ].copy()

    print(f"Labelled complaints: {len(data)}")

    print("\nLabel counts:")
    print(data[label_column].value_counts())

    if len(data) < 30:
        raise ValueError(
            f"Not enough training examples for {model_name}."
        )

    if set(data[label_column].unique()) != set(expected_labels):
        raise ValueError(
            f"Some expected {model_name} labels are missing. "
            f"Expected: {expected_labels}"
        )

    X = data[text_column].astype(str)
    y = data[label_column]

    print(f"\nTraining {model_name} classifier...")

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                max_features=10000,
                stop_words="english",
                ngram_range=(1, 2),
                min_df=2
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced"
            )
        )
    ])

    model.fit(X, y)

    joblib.dump(model, model_path)

    print(f"{model_name} model saved to: {model_path}")

    return model


# --------------------------------------------------
# TRAIN SENTIMENT MODEL
# --------------------------------------------------

def train_sentiment_model():

    return train_text_classifier(
        csv_path=SENTIMENT_DATA_PATH,
        text_column="Complaint",
        label_column="Sentiment",
        model_path=SENTIMENT_MODEL_PATH,
        model_name="Sentiment",
        expected_labels=[
            "Positive",
            "Negative",
            "Neutral"
        ]
    )


# --------------------------------------------------
# TRAIN URGENCY MODEL
# --------------------------------------------------

def train_urgency_model():

    return train_text_classifier(
        csv_path=URGENCY_DATA_PATH,
        text_column="Complaint",
        label_column="Urgency",
        model_path=URGENCY_MODEL_PATH,
        model_name="Urgency",
        expected_labels=[
            "High",
            "Medium",
            "Low"
        ]
    )


# --------------------------------------------------
# TRAIN ROUTING MODEL
# --------------------------------------------------

def train_routing_model():

    return train_text_classifier(
        csv_path=ROUTING_DATA_PATH,
        text_column="Complaint",
        label_column="Routing category",
        model_path=ROUTING_MODEL_PATH,
        model_name="Ticket Routing",
        expected_labels=[
            "Fraud & Security",
            "Banking Support",
            "Credit Reporting",
            "Loans & Mortgage",
            "Payments & Transfers",
            "Debt Collection",
            "General Customer Support"
        ]
    )


# --------------------------------------------------
# TRAIN PREMADE RESPONSE MODEL
# --------------------------------------------------

def train_response_model():

    if not os.path.exists(RESPONSE_DATA_PATH):
        raise FileNotFoundError(
            f"File not found: {RESPONSE_DATA_PATH}"
        )

    data = pd.read_csv(RESPONSE_DATA_PATH)

    if "Response category" not in data.columns:
        raise ValueError(
            "Response CSV must contain a 'Response category' column."
        )

    response_categories = sorted(
        data["Response category"]
        .dropna()
        .astype(str)
        .str.strip()
        .unique()
        .tolist()
    )

    return train_text_classifier(
        csv_path=RESPONSE_DATA_PATH,
        text_column="Complaint",
        label_column="Response category",
        model_path=RESPONSE_MODEL_PATH,
        model_name="Premade Response",
        expected_labels=response_categories
    )


# --------------------------------------------------
# RUN CUSTOMER TICKET ANALYZER
# --------------------------------------------------

def run_analyzer():

    print("\nLoading Traditional ML models...")

    if not os.path.exists(CATEGORY_MODEL_PATH):
        raise FileNotFoundError(
            f"Category model not found: {CATEGORY_MODEL_PATH}. "
            "Run src/train_classifier.py first."
        )

    category_model = joblib.load(CATEGORY_MODEL_PATH)
    sentiment_model = joblib.load(SENTIMENT_MODEL_PATH)
    urgency_model = joblib.load(URGENCY_MODEL_PATH)
    routing_model = joblib.load(ROUTING_MODEL_PATH)
    response_model = joblib.load(RESPONSE_MODEL_PATH)

    # Load the premade response templates
    response_data = pd.read_csv(RESPONSE_DATA_PATH)

    response_templates = (
        response_data
        .dropna(subset=["Response category", "Premade response"])
        .drop_duplicates(subset=["Response category"])
        .set_index("Response category")["Premade response"]
        .to_dict()
    )

    print("\n" + "=" * 50)
    print("TRADITIONAL ML CUSTOMER TICKET ANALYZER")
    print("=" * 50)

    while True:

        complaint = input(
            "\nEnter a customer complaint (or type 'exit' to quit):\n"
        ).strip()

        if complaint.lower() == "exit":
            print("Exiting system.")
            break

        if not complaint:
            print("Please enter a complaint.")
            continue

        # Make predictions
        category = category_model.predict([complaint])[0]
        sentiment = sentiment_model.predict([complaint])[0]
        urgency = urgency_model.predict([complaint])[0]
        routing = routing_model.predict([complaint])[0]
        response_category = response_model.predict([complaint])[0]

        # Retrieve the corresponding premade response
        premade_response = response_templates.get(
            response_category,
            "Thank you for contacting us. Please contact your financial institution through its official support channels for assistance."
        )

        # Display results
        print("\n" + "=" * 50)
        print("CUSTOMER TICKET ANALYSIS")
        print("=" * 50)

        print(f"\nProduct category: {category}")
        print(f"Customer sentiment: {sentiment}")
        print(f"Urgency level: {urgency}")
        print(f"Routing department: {routing}")

        print(f"\nResponse category: {response_category}")
        print("\nSuggested customer response:")
        print(premade_response)

        print("\n" + "=" * 50)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    train_sentiment_model()
    train_urgency_model()
    train_routing_model()
    train_response_model()

    run_analyzer()

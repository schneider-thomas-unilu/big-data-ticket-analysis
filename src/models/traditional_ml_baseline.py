
import os
import joblib
import pandas as pd

# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

CATEGORY_MODEL_PATH = "results/traditional_ml_classifier.joblib"
SENTIMENT_MODEL_PATH = "results/traditional_ml_sentiment.joblib"
URGENCY_MODEL_PATH = "results/traditional_ml_urgency.joblib"
ROUTING_MODEL_PATH = "results/traditional_ml_routing.joblib"
RESPONSE_MODEL_PATH = "results/traditional_ml_response.joblib"

RESPONSE_DATA_PATH = "data/processed/premade_response_training_labels.csv"


# --------------------------------------------------
# RUN CUSTOMER TICKET ANALYZER
# --------------------------------------------------

def run_analyzer():

    print("\nLoading all five Traditional ML models...")

    model_paths = [
        CATEGORY_MODEL_PATH,
        SENTIMENT_MODEL_PATH,
        URGENCY_MODEL_PATH,
        ROUTING_MODEL_PATH,
        RESPONSE_MODEL_PATH
    ]

    for path in model_paths:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model not found: {path}")

    category_model = joblib.load(CATEGORY_MODEL_PATH)
    sentiment_model = joblib.load(SENTIMENT_MODEL_PATH)
    urgency_model = joblib.load(URGENCY_MODEL_PATH)
    routing_model = joblib.load(ROUTING_MODEL_PATH)
    response_model = joblib.load(RESPONSE_MODEL_PATH)

    # Load premade response templates
    response_data = pd.read_csv(RESPONSE_DATA_PATH)

    response_templates = (
        response_data
        .dropna(subset=["Response category", "Premade response"])
        .drop_duplicates(subset=["Response category"])
        .set_index("Response category")["Premade response"]
        .to_dict()
    )

    print("\nAll five models loaded successfully!")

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

        # Make predictions using all five models
        category = category_model.predict([complaint])[0]
        sentiment = sentiment_model.predict([complaint])[0]
        urgency = urgency_model.predict([complaint])[0]
        routing = routing_model.predict([complaint])[0]
        response_category = response_model.predict([complaint])[0]

        # Retrieve corresponding premade response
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
    run_analyzer()

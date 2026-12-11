
import os
import time
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline


# ==================================================
# CONFIGURATION
# ==================================================

DATA_DIR = "data/train_test"
RESULTS_DIR = "results"

DATASETS = {
    "product": {
        "file": "product_training_sample.parquet",
        "text_column": "Consumer complaint narrative",
        "label_column": "Product",
        "model_file": "traditional_ml_classifier.joblib"
    },
    "sentiment": {
        "file": "sentiment_training_labels.csv",
        "format": "csv",
        "text_column": "Complaint",
        "label_column": "Sentiment",
        "model_file": "traditional_ml_sentiment.joblib"
    },
    "urgency": {
        "file": "urgency_training_labels.csv",
        "format": "csv",
        "text_column": "Complaint",
        "label_column": "Urgency",
        "model_file": "traditional_ml_urgency.joblib"
    },
    "routing": {
        "file": "routing_training_labels.csv",
        "format": "csv",
        "text_column": "Complaint",
        "label_column": "Routing category",
        "model_file": "traditional_ml_routing.joblib"
    },
    "response": {
        "file": "premade_response_training_labels.csv",
        "format": "csv",
        "text_column": "Complaint",
        "label_column": "Response category",
        "model_file": "traditional_ml_response.joblib"
    }
}


# ==================================================
# CREATE MODEL PIPELINE
# ==================================================

def create_model():

    return Pipeline([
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


# ==================================================
# GENERIC TRAINING FUNCTION
# ==================================================

def train_text_classifier(name, config):

    dataset_path = os.path.join(
        DATA_DIR,
        config["file"]
    )

    model_path = os.path.join(
        RESULTS_DIR,
        config["model_file"]
    )

    print("\n" + "=" * 60)
    print(f"TRAINING {name.upper()} CLASSIFIER")
    print("=" * 60)

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"Training dataset not found: {dataset_path}"
        )

    # Load CSV or Parquet
    if config.get("format") == "csv":
        data = pd.read_csv(dataset_path)
    else:
        data = pd.read_parquet(dataset_path)

    text_column = config["text_column"]
    label_column = config["label_column"]

    # Validate columns
    required_columns = [text_column, label_column]

    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns in {dataset_path}: "
            f"{missing_columns}"
        )

    # Clean data
    data = data.dropna(
        subset=[text_column, label_column]
    ).copy()

    data[text_column] = (
        data[text_column].astype(str).str.strip()
    )

    data[label_column] = (
        data[label_column].astype(str).str.strip()
    )

    data = data[
        (data[text_column] != "")
        & (data[label_column] != "")
    ].copy()

    if len(data) < 30:
        raise ValueError(
            f"Not enough training records for {name}: {len(data)}"
        )

    # Display dataset information
    print(f"Total records: {len(data):,}")
    print(f"Number of classes: {data[label_column].nunique()}")

    print("\nClass distribution:")
    print(data[label_column].value_counts())

    X = data[text_column]
    y = data[label_column]

    # Create model
    model = create_model()

    # --------------------------------------------------
    # PRODUCT: 80/20 TRAIN-TEST SPLIT
    # --------------------------------------------------

    if name == "product":

        if y.value_counts().min() < 2:
            raise ValueError(
                "Every product class needs at least "
                "two examples for stratified splitting."
            )

        print("\nUsing 80/20 stratified train-test split.")

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        print(f"Training records: {len(X_train):,}")
        print(f"Testing records: {len(X_test):,}")

        print("\nFitting product classifier...")

        model.fit(X_train, y_train)

        # Evaluate product classifier
        predictions = model.predict(X_test)

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        print(f"\nProduct accuracy: {accuracy:.4f}")

        print("\nClassification report:")
        print(
            classification_report(
                y_test,
                predictions,
                zero_division=0
            )
        )

        training_records = len(X_train)
        testing_records = len(X_test)

    # --------------------------------------------------
    # OTHER FOUR: TRAIN ON ALL AVAILABLE RECORDS
    # --------------------------------------------------

    else:

        print(
            f"\nTraining {name} classifier on all "
            f"{len(data):,} available records."
        )

        print("\nFitting model...")

        model.fit(X, y)

        training_records = len(X)
        testing_records = 0
        accuracy = None

        print(f"\n{name.capitalize()} classifier trained successfully.")

        print(
            "No internal test split used. "
            "Evaluate separately using unseen evaluation data."
        )

    # Save model
    joblib.dump(model, model_path)

    print(f"\nModel saved: {model_path}")

    return {
        "model": name,
        "training_records": training_records,
        "testing_records": testing_records,
        "classes": y.nunique(),
        "accuracy": accuracy,
        "model_path": model_path
    }


# ==================================================
# MAIN TRAINING PIPELINE
# ==================================================

def main():

    start_time = time.time()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 60)
    print("TRADITIONAL ML - FIVE CLASSIFIER TRAINING")
    print("=" * 60)

    results = []

    for name, config in DATASETS.items():

        result = train_text_classifier(
            name,
            config
        )

        results.append(result)

    # Training summary
    results_df = pd.DataFrame(results)

    print("\n" + "=" * 60)
    print("TRAINING SUMMARY")
    print("=" * 60)

    print(
        results_df[
            [
                "model",
                "training_records",
                "testing_records",
                "classes",
                "accuracy"
            ]
        ].to_string(index=False)
    )

    # Save summary
    summary_path = os.path.join(
        RESULTS_DIR,
        "traditional_ml_training_summary.csv"
    )

    results_df.drop(
        columns=["model_path"]
    ).to_csv(
        summary_path,
        index=False
    )

    elapsed_time = time.time() - start_time

    print("\n" + "=" * 60)
    print("ALL FIVE CLASSIFIERS TRAINED SUCCESSFULLY")
    print("=" * 60)

    print(f"Training summary: {summary_path}")
    print(f"Total execution time: {elapsed_time:.2f} seconds")


# ==================================================
# EXECUTION
# ==================================================

if __name__ == "__main__":
    main()

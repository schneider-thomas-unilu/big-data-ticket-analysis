import os
import time
import joblib
import pandas as pd

from pyspark.sql import SparkSession
from pyspark.sql.functions import col

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.pipeline import Pipeline


DATA_PATH = "data/processed/complaints_with_narratives"
MODEL_PATH = "results/traditional_ml_classifier.joblib"
SAMPLE_PATH = "data/processed/product_training_sample.parquet"
SAMPLE_SIZE = 100_000


def main():
    start_time = time.time()

    print("Loading complaint data with Spark...")

    spark = (
        SparkSession.builder
        .appName("TraditionalMLClassifier")
        .master("local[2]")
        .config("spark.driver.memory", "8g")
        .getOrCreate()
    )

    try:
        df = (
            spark.read.parquet(DATA_PATH)
            .select(
                "Complaint ID",
                "Consumer complaint narrative",
                "Product"
            )
            .filter(
                col("Consumer complaint narrative").isNotNull()
                & (col("Consumer complaint narrative") != "")
                & col("Product").isNotNull()
            )
        )

        print(f"Available complaints: {df.count():,}")

        print(f"Taking a sample of {SAMPLE_SIZE:,} complaints...")

        sample_df = df.limit(SAMPLE_SIZE).toPandas()

    finally:
        spark.stop()

    # Remove any remaining empty values
    sample_df = sample_df.dropna()
    sample_df = sample_df[
        sample_df["Consumer complaint narrative"].str.strip() != ""
    ]

    # Save the exact sample used for training and internal testing
    os.makedirs("data/processed", exist_ok=True)

    sample_df.to_parquet(
        SAMPLE_PATH,
        index=False
    )

    print(f"Training sample saved to: {SAMPLE_PATH}")

    X = sample_df["Consumer complaint narrative"]
    y = sample_df["Product"]

    print(f"Training sample size: {len(sample_df):,}")
    print(f"Number of categories: {y.nunique()}")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\nTraining TF-IDF + Logistic Regression...")

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                max_features=20_000,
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

    model.fit(X_train, y_train)

    print("\nEvaluating model...")

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print(f"\nAccuracy: {accuracy:.4f}")
    print("\nClassification report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, predictions))

    os.makedirs("results", exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    elapsed_time = time.time() - start_time

    print(f"\nModel saved to: {MODEL_PATH}")
    print(f"Total execution time: {elapsed_time:.2f} seconds")
    print("\nTraditional ML training completed successfully!")


if __name__ == "__main__":
    main()

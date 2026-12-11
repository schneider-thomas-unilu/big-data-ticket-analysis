
import os
import time
import threading

import joblib
import pandas as pd
import psutil

import sys
from pathlib import Path

# Add project src directory to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_DIR))

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support
)

# Import the existing RAG functions
from models.customer_support_rag import (
    load_models as load_rag_models,
    build_knowledge_index,
    analyze_complaint
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

TEST_DATA_PATH = "data/train_test/evaluation_dataset.csv"

RESULTS_PATH = "results"

CATEGORY_MODEL_PATH = "results/traditional_ml_classifier.joblib"
SENTIMENT_MODEL_PATH = "results/traditional_ml_sentiment.joblib"
URGENCY_MODEL_PATH = "results/traditional_ml_urgency.joblib"
ROUTING_MODEL_PATH = "results/traditional_ml_routing.joblib"
RESPONSE_MODEL_PATH = "results/traditional_ml_response.joblib"
RESPONSE_SAMPLE_INTERVAL = 20
RESPONSE_COMPARISON_PATH = (
    "results/response_comparison.csv"
)

RESPONSE_DATA_PATH = (
    "data/train_test/premade_response_training_labels.csv"
)

PREDICTIONS_PATH = (
    "results/evaluation_predictions.csv"
)

METRICS_PATH = (
    "results/evaluation_metrics.csv"
)

PERFORMANCE_PATH = (
    "results/evaluation_performance.csv"
)

TASKS = {
    "Product category": "product_category",
    "Sentiment": "sentiment",
    "Urgency": "urgency",
    "Routing department": "routing_department",
    "Response category": "response_category"
}


# --------------------------------------------------
# MEMORY MONITOR
# --------------------------------------------------

class PeakMemoryMonitor:

    def __init__(self, interval=0.2):
        self.interval = interval
        self.peak_memory_mb = 0
        self.running = False
        self.thread = None

    def get_memory_usage(self):

        pids = set()

        try:
            main_process = psutil.Process(os.getpid())

            pids.add(main_process.pid)

            for child in main_process.children(recursive=True):
                pids.add(child.pid)

        except psutil.Error:
            pass

        # Include Ollama and its model runner processes.
        # These may run outside the Python process tree.
        for process in psutil.process_iter(["pid", "name"]):

            try:
                name = (process.info["name"] or "").lower()

                if "ollama" in name or "llama-server" in name:
                    pids.add(process.info["pid"])

            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

        total_memory = 0

        for pid in pids:

            try:
                process = psutil.Process(pid)
                total_memory += process.memory_info().rss

            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

        return total_memory / (1024 ** 2)

    def monitor(self):

        while self.running:

            memory = self.get_memory_usage()

            self.peak_memory_mb = max(
                self.peak_memory_mb,
                memory
            )

            time.sleep(self.interval)

    def start(self):

        self.peak_memory_mb = self.get_memory_usage()
        self.running = True

        self.thread = threading.Thread(
            target=self.monitor,
            daemon=True
        )

        self.thread.start()

    def stop(self):

        self.running = False

        if self.thread:
            self.thread.join()

        self.peak_memory_mb = max(
            self.peak_memory_mb,
            self.get_memory_usage()
        )

        return self.peak_memory_mb


# --------------------------------------------------
# LOAD AND VALIDATE TEST DATA
# --------------------------------------------------

def load_test_data():

    print("\nLoading evaluation dataset...")

    if not os.path.exists(TEST_DATA_PATH):
        raise FileNotFoundError(TEST_DATA_PATH)

    data = pd.read_csv(TEST_DATA_PATH)

    required_columns = [
        "Complaint",
        "Product category",
        "Sentiment",
        "Urgency",
        "Routing department",
        "Response category"
    ]

    missing = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing evaluation columns: {missing}"
        )

    if len(data) == 0:
        raise ValueError("The evaluation dataset is empty.")

    if data[required_columns].isnull().any().any():
        raise ValueError(
            "Some complaints or evaluation labels are missing."
        )

    print(f"Loaded {len(data)} test complaints.")

    return data


# --------------------------------------------------
# SAVE INTERMEDIATE RESULTS
# --------------------------------------------------

def save_predictions(records):

    pd.DataFrame(records).to_csv(
        PREDICTIONS_PATH,
        index=False
    )

# --------------------------------------------------
# EXPORT RESPONSE COMPARISON SAMPLE
# --------------------------------------------------

def save_response_comparison(records):

    predictions = pd.DataFrame(records)

    # Select every 20th complaint (20, 40, 60, ...)
    sampled = predictions.iloc[
        RESPONSE_SAMPLE_INTERVAL - 1::RESPONSE_SAMPLE_INTERVAL
    ]

    comparison = pd.DataFrame({
        "Complaint ID": sampled["Test ID"],
        "Complaint": sampled["Complaint"],
        "ML response": sampled["ML Customer response"],
        "RAG response": sampled["RAG Customer response"],
        "ML grade": "",
        "RAG grade": ""
    })

    comparison.to_csv(
        RESPONSE_COMPARISON_PATH,
        index=False
    )

    print(
        f"\nResponse comparison saved: "
        f"{RESPONSE_COMPARISON_PATH}"
    )

    print(
        f"Selected {len(comparison)} complaints "
        f"for qualitative evaluation."
    )


# --------------------------------------------------
# RUN TRADITIONAL ML MODEL
# --------------------------------------------------

def evaluate_traditional_ml(data, records):

    print("\n" + "=" * 60)
    print("TRADITIONAL ML EVALUATION")
    print("=" * 60)

    required_models = [
        CATEGORY_MODEL_PATH,
        SENTIMENT_MODEL_PATH,
        URGENCY_MODEL_PATH,
        ROUTING_MODEL_PATH,
        RESPONSE_MODEL_PATH,
        RESPONSE_DATA_PATH
    ]

    for path in required_models:

        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Required model or file not found: {path}"
            )

    monitor = PeakMemoryMonitor()
    monitor.start()

    total_start = time.perf_counter()

    # Load saved models
    load_start = time.perf_counter()

    category_model = joblib.load(CATEGORY_MODEL_PATH)
    sentiment_model = joblib.load(SENTIMENT_MODEL_PATH)
    urgency_model = joblib.load(URGENCY_MODEL_PATH)
    routing_model = joblib.load(ROUTING_MODEL_PATH)
    response_model = joblib.load(RESPONSE_MODEL_PATH)

    response_data = pd.read_csv(RESPONSE_DATA_PATH)

    response_templates = (
        response_data
        .dropna(subset=[
            "Response category",
            "Premade response"
        ])
        .drop_duplicates(subset=["Response category"])
        .set_index("Response category")["Premade response"]
        .to_dict()
    )

    load_time = time.perf_counter() - load_start

    print(f"Model loading time: {load_time:.2f} seconds")

    # Run predictions
    inference_start = time.perf_counter()

    for i, complaint in enumerate(data["Complaint"]):

        print(f"ML: Complaint {i + 1}/{len(data)}")

        try:

            product = category_model.predict([complaint])[0]
            sentiment = sentiment_model.predict([complaint])[0]
            urgency = urgency_model.predict([complaint])[0]
            routing = routing_model.predict([complaint])[0]
            response_category = response_model.predict([complaint])[0]

            premade_response = response_templates.get(
                response_category,
                ""
            )

            records[i].update({
                "ML Product category": product,
                "ML Sentiment": sentiment,
                "ML Urgency": urgency,
                "ML Routing department": routing,
                "ML Response category": response_category,
                "ML Customer response": premade_response,
                "ML Error": ""
            })

        except Exception as error:

            records[i]["ML Error"] = str(error)

        # Save progress after each complaint
        save_predictions(records)

    inference_time = time.perf_counter() - inference_start

    total_time = time.perf_counter() - total_start

    peak_memory = monitor.stop()

    count = len(data)

    performance = {
        "Model": "Traditional ML",
        "Model loading time (seconds)": round(load_time, 2),
        "Index building time (seconds)": 0,
        "Inference time (seconds)": round(inference_time, 2),
        "Total time including setup (seconds)": round(total_time, 2),
        "Inference throughput (complaints/second)": round(
            count / inference_time, 4
        ),
        "End-to-end throughput (complaints/second)": round(
            count / total_time, 4
        ),
        "Peak memory (MB)": round(peak_memory, 2)
    }

    print("\nTraditional ML evaluation completed.")

    return performance


# --------------------------------------------------
# RUN LLM + RAG MODEL
# --------------------------------------------------

def evaluate_rag(data, records):

    print("\n" + "=" * 60)
    print("LLM + RAG EVALUATION")
    print("=" * 60)

    monitor = PeakMemoryMonitor()
    monitor.start()

    total_start = time.perf_counter()

    # Load embedding model and connect to Phi-3
    load_start = time.perf_counter()

    llm = load_rag_models()

    load_time = time.perf_counter() - load_start

    print(f"RAG model loading time: {load_time:.2f} seconds")

    # Build knowledge index
    index_start = time.perf_counter()

    index = build_knowledge_index()

    index_time = time.perf_counter() - index_start

    print(f"Knowledge index building time: {index_time:.2f} seconds")

    # Run all evaluation complaints
    inference_start = time.perf_counter()

    for i, complaint in enumerate(data["Complaint"]):

        print("\n" + "-" * 60)
        print(f"RAG: Complaint {i + 1}/{len(data)}")
        print("-" * 60)

        try:

            results = analyze_complaint(
                complaint,
                index,
                llm
            )

            if results is None:
                raise ValueError("RAG returned no valid JSON result.")

            records[i].update({
                "RAG Product category": results.get(
                    "product_category", ""
                ),
                "RAG Sentiment": results.get(
                    "sentiment", ""
                ),
                "RAG Urgency": results.get(
                    "urgency", ""
                ),
                "RAG Routing department": results.get(
                    "routing_department", ""
                ),
                "RAG Response category": results.get(
                    "response_category", ""
                ),
                "RAG Customer response": results.get(
                    "customer_response", ""
                ),
                "RAG Error": ""
            })

        except Exception as error:

            records[i]["RAG Error"] = str(error)

            print(f"RAG error: {error}")

        # Save progress after each complaint
        save_predictions(records)

    inference_time = time.perf_counter() - inference_start

    total_time = time.perf_counter() - total_start

    peak_memory = monitor.stop()

    count = len(data)

    performance = {
        "Model": "LLM + RAG (Phi-3 Q4_0)",
        "Model loading time (seconds)": round(load_time, 2),
        "Index building time (seconds)": round(index_time, 2),
        "Inference time (seconds)": round(inference_time, 2),
        "Total time including setup (seconds)": round(total_time, 2),
        "Inference throughput (complaints/second)": round(
            count / inference_time, 4
        ),
        "End-to-end throughput (complaints/second)": round(
            count / total_time, 4
        ),
        "Peak memory (MB)": round(peak_memory, 2)
    }

    print("\nLLM + RAG evaluation completed.")

    return performance



# --------------------------------------------------
# CALCULATE CLASSIFICATION METRICS
# --------------------------------------------------

def calculate_metrics(records):

    print("\nCalculating classification metrics...")

    results = []

    for model_name in ["ML", "RAG"]:

        for task, prediction_field in TASKS.items():

            true_values = [
                str(record[task]).strip().casefold()
                for record in records
            ]

            predicted_values = [
                str(record.get(
                    f"{model_name} {task}",
                    ""
                )).strip().casefold()
                for record in records
            ]

            accuracy = accuracy_score(
                true_values,
                predicted_values
            )

            precision, recall, f1, _ = (
                precision_recall_fscore_support(
                    true_values,
                    predicted_values,
                    average="macro",
                    zero_division=0
                )
            )

            results.append({
                "Model": (
                    "Traditional ML" if model_name == "ML"
                    else "LLM + RAG"
                ),
                "Task": task,
                "Accuracy": round(accuracy, 4),
                "Precision (macro)": round(precision, 4),
                "Recall (macro)": round(recall, 4),
                "F1-score (macro)": round(f1, 4),
                "Test complaints": len(records)
            })

    metrics = pd.DataFrame(results)

    metrics.to_csv(
        METRICS_PATH,
        index=False
    )

    return metrics



# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    os.makedirs(RESULTS_PATH, exist_ok=True)

    data = load_test_data()

    # Create one record for each complaint
    records = []

    for i, row in data.iterrows():

        records.append({
            "Test ID": i + 1,
            "Complaint": row["Complaint"],
            "Product category": row["Product category"],
            "Sentiment": row["Sentiment"],
            "Urgency": row["Urgency"],
            "Routing department": row["Routing department"],
            "Response category": row["Response category"],
            "ML Product category": "",
            "ML Sentiment": "",
            "ML Urgency": "",
            "ML Routing department": "",
            "ML Response category": "",
            "ML Customer response": "",
            "ML Error": "",
            "RAG Product category": "",
            "RAG Sentiment": "",
            "RAG Urgency": "",
            "RAG Routing department": "",
            "RAG Response category": "",
            "RAG Customer response": "",
            "RAG Error": ""
        })

    # Run both models
    ml_performance = evaluate_traditional_ml(
        data,
        records
    )

    rag_performance = evaluate_rag(
        data,
        records
    )

    # Export every 20th complaint for response comparison
    save_response_comparison(records)

    # Calculate metrics
    metrics = calculate_metrics(records)

    # Save performance results
    performance = pd.DataFrame([
        ml_performance,
        rag_performance
    ])

    performance.to_csv(
        PERFORMANCE_PATH,
        index=False
    )

    # Final prediction file
    save_predictions(records)

    # Display results
    print("\n" + "=" * 60)
    print("CLASSIFICATION EVALUATION RESULTS")
    print("=" * 60)

    print(metrics.to_string(index=False))

    print("\n" + "=" * 60)
    print("SCALABILITY AND PERFORMANCE RESULTS")
    print("=" * 60)

    print(performance.to_string(index=False))
    print(
        f"Response comparison: {RESPONSE_COMPARISON_PATH}"
    )
    print("\nAll evaluation files saved successfully.")

    print(f"\nPredictions: {PREDICTIONS_PATH}")
    print(f"Metrics: {METRICS_PATH}")
    print(f"Performance: {PERFORMANCE_PATH}")


if __name__ == "__main__":
    main()

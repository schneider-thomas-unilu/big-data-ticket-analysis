
import os
import re
import sys
import pandas as pd

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.sql.functions import row_number


os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable


# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

NARRATIVE_PATH = "data/processed/complaints_with_narratives"

PRODUCT_SAMPLE_PATH = (
    "data/processed/product_training_sample.parquet"
)

TRAINING_FILES = [
    "data/processed/sentiment_training_labels.csv",
    "data/processed/urgency_training_labels.csv",
    "data/processed/routing_training_labels.csv",
    "data/processed/premade_response_training_labels.csv"
]

OUTPUT_PATH = "data/processed/evaluation_dataset.csv"

EVALUATION_SIZE = 200
RANDOM_SEED = 42


# --------------------------------------------------
# NORMALIZE COMPLAINT TEXT
# --------------------------------------------------

def normalize_text(text):

    if pd.isna(text):
        return ""

    return re.sub(
        r"\s+",
        " ",
        str(text).strip().lower()
    )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("Creating evaluation dataset...")

    spark = (
        SparkSession.builder
        .appName("CreateEvaluationDataset")
        .master("local[2]")
        .config("spark.driver.memory", "8g")
        .config("spark.pyspark.python", sys.executable)
        .config(
            "spark.sql.execution.arrow.pyspark.enabled",
            "false"
        )
        .getOrCreate()
    )

    try:

        # --------------------------------------------------
        # LOAD COMPLAINT DATA
        # --------------------------------------------------

        print("\nLoading CFPB narrative dataset...")

        df = spark.read.parquet(NARRATIVE_PATH)

        complaints = df.select(
            F.col(
                "Consumer complaint narrative"
            ).alias("Complaint"),

            F.col("Product").alias("Product category"),

            F.to_date(
                F.col("Date received"),
                "yyyy-MM-dd"
            ).alias("Date received")
        ).filter(
            F.col("Complaint").isNotNull()
            & (F.trim(F.col("Complaint")) != "")
            & F.col("Product category").isNotNull()
            & F.col("Date received").isNotNull()
        )

        print("Narrative dataset loaded.")

        # --------------------------------------------------
        # EXCLUDE EXACT PRODUCT CLASSIFIER TRAINING SAMPLE
        # --------------------------------------------------

        print(
            "\nExcluding product classifier training sample..."
        )

        if not os.path.exists(PRODUCT_SAMPLE_PATH):

            raise FileNotFoundError(
                f"Product training sample not found: "
                f"{PRODUCT_SAMPLE_PATH}"
            )

        product_training = spark.read.parquet(
            PRODUCT_SAMPLE_PATH
        )

        product_training_keys = product_training.select(
            F.lower(
                F.regexp_replace(
                    F.trim(
                        F.col(
                            "Consumer complaint narrative"
                        )
                    ),
                    r"\s+",
                    " "
                )
            ).alias("Complaint_key")
        ).distinct()

        excluded = product_training_keys

        print(
            f"Product training complaints loaded: "
            f"{product_training.count():,}"
        )

        # --------------------------------------------------
        # EXCLUDE THE FOUR OTHER TRAINING DATASETS
        # --------------------------------------------------

        print(
            "\nLoading existing training complaints..."
        )

        training_complaints = []

        for file_path in TRAINING_FILES:

            if not os.path.exists(file_path):

                raise FileNotFoundError(
                    f"Training file not found: {file_path}"
                )

            training_data = pd.read_csv(file_path)

            if "Complaint" not in training_data.columns:

                raise ValueError(
                    f"Missing Complaint column in {file_path}"
                )

            training_complaints.extend(
                training_data["Complaint"]
                .dropna()
                .astype(str)
                .tolist()
            )

        training_keys = {
            normalize_text(complaint)
            for complaint in training_complaints
            if normalize_text(complaint)
        }

        print(
            f"Unique complaints in other training datasets: "
            f"{len(training_keys):,}"
        )

        training_spark = spark.createDataFrame(
            [(value,) for value in training_keys],
            ["Complaint_key"]
        )

        excluded = excluded.unionByName(
            training_spark
        ).distinct()

        # --------------------------------------------------
        # NORMALIZE AND EXCLUDE PREVIOUSLY USED COMPLAINTS
        # --------------------------------------------------

        print(
            "\nRemoving previously used complaints..."
        )

        candidates = complaints.withColumn(
            "Complaint_key",
            F.lower(
                F.regexp_replace(
                    F.trim(F.col("Complaint")),
                    r"\s+",
                    " "
                )
            )
        )

        candidates = candidates.join(
            excluded,
            on="Complaint_key",
            how="left_anti"
        )

        candidates = candidates.dropDuplicates(
            ["Complaint_key"]
        )

        # --------------------------------------------------
        # CREATE MONTHLY GROUPS
        # --------------------------------------------------

        print(
            "\nPreparing monthly random sampling..."
        )

        candidates = candidates.withColumn(
            "YearMonth",
            F.date_format(
                "Date received",
                "yyyy-MM"
            )
        )

        monthly_counts = (
            candidates
            .groupBy("YearMonth")
            .count()
            .orderBy("YearMonth")
            .collect()
        )

        if not monthly_counts:

            raise ValueError(
                "No eligible complaints remain after exclusions."
            )

        total_candidates = sum(
            row["count"] for row in monthly_counts
        )

        if total_candidates < EVALUATION_SIZE:

            raise ValueError(
                f"Only {total_candidates} eligible complaints "
                f"remain. Cannot select {EVALUATION_SIZE}."
            )

        # Proportional allocation with largest-remainder rounding.

        allocations = []

        for row in monthly_counts:

            exact = (
                row["count"] / total_candidates
            ) * EVALUATION_SIZE

            allocations.append({
                "YearMonth": row["YearMonth"],
                "available": row["count"],
                "quota": int(exact),
                "remainder": exact - int(exact)
            })

        remaining = EVALUATION_SIZE - sum(
            item["quota"] for item in allocations
        )

        for item in sorted(
            allocations,
            key=lambda x: x["remainder"],
            reverse=True
        )[:remaining]:

            item["quota"] += 1

        # Do not request more complaints than a month contains.

        for item in allocations:

            item["quota"] = min(
                item["quota"],
                item["available"]
            )

        # Redistribute any unused quota.

        allocated = sum(
            item["quota"] for item in allocations
        )

        while allocated < EVALUATION_SIZE:

            eligible = [
                item for item in allocations
                if item["quota"] < item["available"]
            ]

            if not eligible:

                raise ValueError(
                    "Unable to allocate 200 evaluation complaints."
                )

            for item in eligible:

                if allocated >= EVALUATION_SIZE:
                    break

                item["quota"] += 1
                allocated += 1

        # --------------------------------------------------
        # RANDOMLY SELECT COMPLAINTS FROM EACH MONTH
        # --------------------------------------------------

        print(
            "\nSelecting 200 random complaints across months..."
        )

        allocation_df = spark.createDataFrame(
            [
                (item["YearMonth"], item["quota"])
                for item in allocations
                if item["quota"] > 0
            ],
            ["YearMonth", "quota"]
        )

        window = (
            Window
            .partitionBy("YearMonth")
            .orderBy(F.rand(RANDOM_SEED))
        )

        evaluation_spark = (
            candidates
            .join(
                allocation_df,
                on="YearMonth"
            )
            .withColumn(
                "row_number",
                row_number().over(window)
            )
            .filter(
                F.col("row_number") <= F.col("quota")
            )
            .select(
                "Complaint",
                "Product category",
                "Date received"
            )
        )

        evaluation = evaluation_spark.toPandas()

        selected_dates = pd.to_datetime(
            evaluation["Date received"]
        )

        if len(evaluation) != EVALUATION_SIZE:

            raise ValueError(
                f"Expected {EVALUATION_SIZE} complaints, "
                f"but found {len(evaluation)}."
            )

        # --------------------------------------------------
        # VERIFY DUPLICATES
        # --------------------------------------------------

        if evaluation["Complaint"].apply(
            normalize_text
        ).duplicated().any():

            raise ValueError(
                "Duplicate complaints found in evaluation dataset."
            )

        # --------------------------------------------------
        # ADD EMPTY GROUND-TRUTH COLUMNS
        # --------------------------------------------------

        evaluation["Sentiment"] = ""
        evaluation["Urgency"] = ""
        evaluation["Routing department"] = ""
        evaluation["Response category"] = ""

        # --------------------------------------------------
        # SAVE CSV
        # --------------------------------------------------

        final_evaluation = evaluation[
            [
                "Complaint",
                "Product category",
                "Sentiment",
                "Urgency",
                "Routing department",
                "Response category"
            ]
        ]

        os.makedirs(
            "data/processed",
            exist_ok=True
        )

        final_evaluation.to_csv(
            OUTPUT_PATH,
            index=False,
            encoding="utf-8-sig"
        )

        # --------------------------------------------------
        # DISPLAY RESULTS
        # --------------------------------------------------

        print("\n" + "=" * 55)
        print("EVALUATION DATASET CREATED")
        print("=" * 55)

        print(
            f"\nComplaints selected: {len(final_evaluation)}"
        )

        print(f"Output file: {OUTPUT_PATH}")

        print("\nDistribution by month:")

        evaluation_spark.groupBy(
            F.date_format(
                "Date received",
                "yyyy-MM"
            ).alias("YearMonth")
        ).count().orderBy(
            "YearMonth"
        ).show(100, truncate=False)

        print("\nDistribution by year:")

        print(
            selected_dates.dt.year
            .value_counts()
            .sort_index()
        )

        print("\nProduct category distribution:")

        print(
            final_evaluation[
                "Product category"
            ].value_counts()
        )

        print("\nGround-truth columns left empty:")

        print(
            "Sentiment, Urgency, "
            "Routing department, Response category"
        )

        print("\nFirst five complaints:")

        print(
            final_evaluation[
                ["Complaint", "Product category"]
            ].head().to_string(index=False)
        )

        print("\nCompleted successfully.")

    finally:

        spark.stop()


if __name__ == "__main__":
    main()


from pyspark.sql import SparkSession
from pyspark.sql import functions as F


INPUT_PATH = "data/processed/complaints"
OUTPUT_PATH = "data/processed/complaints_with_narratives"


def main():
    spark = (
        SparkSession.builder
        .appName("ExtractComplaintNarratives")
        .master("local[2]")
        .config("spark.driver.memory", "8g")
        .getOrCreate()
    )

    try:
        # 1. Load cleaned dataset
        df = spark.read.parquet(INPUT_PATH)

        # 2. Keep complaints with non-empty narratives
        narrative_df = df.filter(
            F.col("Consumer complaint narrative").isNotNull()
            & (F.trim(F.col("Consumer complaint narrative")) != "")
        )

        # 3. Keep only useful columns
        narrative_df = narrative_df.select(
            "Complaint ID",
            "Date received",
            "Product",
            "Issue",
            "Company",
            "State",
            "Consumer complaint narrative"
        )

        # 4. Save as Parquet
        narrative_df.write.mode("overwrite").parquet(OUTPUT_PATH)

        # 5. Display results
        total = narrative_df.count()

        print("\nNARRATIVE DATASET SUMMARY")
        print("-" * 40)
        print(f"Complaints with narratives: {total:,}")
        print(f"Columns retained: {len(narrative_df.columns)}")
        print(f"Output location: {OUTPUT_PATH}")

        print("\nSample complaints:")
        narrative_df.select(
            "Product",
            "Issue",
            "Consumer complaint narrative"
        ).show(5, truncate=100)

    finally:
        spark.stop()


if __name__ == "__main__":
    main()

from pyspark.sql import SparkSession

DATA_PATH = "data/processed/complaints"


def main():
    spark = (
        SparkSession.builder
        .appName("ValidateComplaintDataset")
        .master("local[2]")
        .config("spark.driver.memory", "8g")
        .getOrCreate()
    )

    try:
        df = spark.read.parquet(DATA_PATH)

        print("\nDATASET VALIDATION")
        print("-" * 40)
        print(f"Total records: {df.count():,}")
        print(f"Total columns: {len(df.columns)}")
        from pyspark.sql import functions as F

        narrative_count = df.filter(
            F.col("Consumer complaint narrative").isNotNull()
            & (F.trim(F.col("Consumer complaint narrative")) != "")
        ).count()

        print(f"Records with narratives: {narrative_count:,}")
        print(f"Records without narratives: {df.count() - narrative_count:,}")

        print("\nColumn names:")
        for column in df.columns:
            print(f"- {column}")

        print("\nSample records:")
        df.select(
            "Complaint ID",
            "Product",
            "Issue",
            "State"
        ).show(5, truncate=True)

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
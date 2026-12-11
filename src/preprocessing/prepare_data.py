
from pathlib import Path
from zipfile import ZipFile
import shutil

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


# Project directories
RAW_DIR = Path("data/raw")
EXTRACTED_DIR = RAW_DIR / "extracted"
OUTPUT_DIR = Path("data/processed/complaints")


def main():

    # 1. Find ZIP files
    zip_files = sorted(RAW_DIR.glob("*.zip"))

    if not zip_files:
        raise FileNotFoundError(f"No ZIP files found in {RAW_DIR}")

    print(f"ZIP files found: {len(zip_files)}")

    # 2. Extract CSV files
    EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
    csv_paths = []

    for zip_path in zip_files:
        print(f"Extracting: {zip_path.name}")

        with ZipFile(zip_path, "r") as archive:
            for member in archive.namelist():

                if not member.lower().endswith(".csv"):
                    continue

                # Use only the CSV filename, not its archive path
                filename = Path(member).name
                destination = EXTRACTED_DIR / filename

                with archive.open(member) as source:
                    with open(destination, "wb") as target:
                        shutil.copyfileobj(source, target)

                csv_paths.append(str(destination.resolve()))

    if not csv_paths:
        raise ValueError("No CSV files found inside the ZIP archives.")

    print(f"\nCSV files extracted: {len(csv_paths)}")

    # 3. Start Spark
    spark = (
        SparkSession.builder
        .appName("CustomerComplaintPreparation")
        .master("local[2]")
        .config("spark.driver.memory", "8g")
        .config("spark.sql.shuffle.partitions", "400")
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )

    try:
        # 4. Load all CSV files
        df = (
            spark.read
            .option("header", True)
            .option("multiLine", True)
            .option("quote", '"')
            .option("escape", '"')
            .option("encoding", "UTF-8")
            .csv(csv_paths)
        )

        print("\nColumns:", len(df.columns))

        if "Complaint ID" not in df.columns:
            raise ValueError("Complaint ID column is missing.")

        # 5. Normalize whitespace and empty strings
        for column in df.columns:
            df = df.withColumn(
                column,
                F.when(
                    F.trim(F.col(column)) == "",
                    F.lit(None)
                ).otherwise(F.trim(F.col(column)))
            )

        # 6. Remove duplicate complaints
        # Compare every column except Complaint ID
        content_columns = [
            column for column in df.columns
            if column != "Complaint ID"
        ]

        rows_before = df.count()

        cleaned = df.dropDuplicates(content_columns)

        # 7. Save consolidated Parquet dataset
        cleaned.write.mode("overwrite").parquet(str(OUTPUT_DIR))

        rows_after = spark.read.parquet(str(OUTPUT_DIR)).count()

        # 8. Print results
        print("\nDATA PREPARATION SUMMARY")
        print("-" * 45)
        print(f"Records before cleaning: {rows_before:,}")
        print(f"Records after cleaning:  {rows_after:,}")
        print(f"Duplicates removed:      {rows_before - rows_after:,}")
        print(f"CSV files processed:     {len(csv_paths)}")
        print(f"Output location:         {OUTPUT_DIR.resolve()}")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()

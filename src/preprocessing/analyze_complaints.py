import time
import psutil
import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


INPUT_PATH = "data/processed/complaints"
OUTPUT_DIR = "results"



def main():
    process = psutil.Process(os.getpid())

    spark = (
        SparkSession.builder
        .appName("ComplaintAnalysis")
        .master("local[2]")
        .config("spark.driver.memory", "8g")
        .getOrCreate()
    )

    try:
        # Get Spark Java process
        java_processes = [
            p for p in process.children(recursive=True)
            if "java" in p.name().lower()
        ]

        if not java_processes:
            raise RuntimeError("Spark Java process not found.")

        java_process = max(
            java_processes,
            key=lambda p: p.memory_info().rss
        )

        # Start performance monitoring
        start_time = time.time()
        initial_memory = java_process.memory_info().rss / (1024 ** 2)

        # 1. Load the cleaned dataset
        df = spark.read.parquet(INPUT_PATH)

        total_records = df.count()
        print(f"Total complaints: {total_records:,}")

        # 2. Count complaints per product
        product_counts = (
            df.groupBy("Product")
            .agg(F.count("*").alias("Number of complaints"))
            .orderBy(F.desc("Number of complaints"))
        )

        product_counts.write.mode("overwrite").option(
            "header", True
        ).csv(f"{OUTPUT_DIR}/complaints_per_product")

        # 3. Count complaints per company
        company_counts = (
            df.groupBy("Company")
            .agg(F.count("*").alias("Number of complaints"))
            .orderBy(F.desc("Number of complaints"))
        )

        company_counts.write.mode("overwrite").option(
            "header", True
        ).csv(f"{OUTPUT_DIR}/complaints_per_company")

        # 4. Count complaints per state
        state_counts = (
            df.groupBy("State")
            .agg(F.count("*").alias("Number of complaints"))
            .orderBy(F.desc("Number of complaints"))
        )

        state_counts.write.mode("overwrite").option(
            "header", True
        ).csv(f"{OUTPUT_DIR}/complaints_per_state")

        # 5. Display results
        print("\nCOMPLAINTS PER PRODUCT")
        product_counts.show(truncate=False)

        print("\nTOP 10 COMPANIES")
        company_counts.show(10, truncate=False)

        print("\nCOMPLAINTS PER STATE")
        state_counts.show(truncate=False)

        # 6. Calculate performance metrics
        end_time = time.time()
        final_memory = java_process.memory_info().rss / (1024 ** 2)

        execution_time = end_time - start_time
        memory_used = final_memory - initial_memory
        processing_speed = total_records / execution_time

        print("\nSPARK PERFORMANCE SUMMARY")
        print("-" * 40)
        print(f"Execution time: {execution_time:.2f} seconds")
        print(f"Initial Java memory: {initial_memory:.2f} MB")
        print(f"Final Java memory: {final_memory:.2f} MB")
        print(f"Java memory difference: {memory_used:.2f} MB")
        print(f"Processing speed: {processing_speed:,.0f} records/second")

        print("\nAnalysis completed successfully!")
        print(f"Results saved in: {OUTPUT_DIR}/")

    finally:
        spark.stop()



if __name__ == "__main__":
    main()

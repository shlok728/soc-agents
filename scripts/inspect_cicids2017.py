
from pathlib import Path
import pandas as pd
import numpy as np
import sqlite3
import os

# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = (
    PROJECT_ROOT / "data" / "raw" / "cicids2017" / "MachineLearningCVE"
)

REPORT_DIR = PROJECT_ROOT / "reports" / "cicids2017"

CHUNK_SIZE = 50_000


# --------------------------------------------------
# DATASET INSPECTION
# --------------------------------------------------

def inspect_dataset():

    csv_files = sorted(DATASET_DIR.glob("*.csv"))

    if not csv_files:
        print(f"No CSV files found: {DATASET_DIR}")
        return

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    summaries = []
    class_counts = {}
    missing_counts = {}
    infinite_counts = {}
    schema_reference = None
    schema_issues = []

    total_records = 0
    total_duplicates = 0
    max_chunk_memory = 0

    print("=" * 70)
    print("CICIDS2017 FULL DATASET INSPECTION")
    print("=" * 70)

    for file in csv_files:

        print(f"\nProcessing: {file.name}")

        file_records = 0
        file_duplicates = 0
        file_memory = 0
        file_labels = {}
        file_missing = {}
        file_infinite = {}

        file_size = os.path.getsize(file) / (1024 ** 2)

        # SQLite provides disk-backed duplicate tracking.
        db_path = REPORT_DIR / "duplicate_tracking.db"

        with sqlite3.connect(db_path) as connection:

            connection.execute(
                "CREATE TABLE IF NOT EXISTS row_hashes "
                "(hash TEXT PRIMARY KEY)"
            )

            connection.execute("DELETE FROM row_hashes")

            for chunk in pd.read_csv(
                file,
                chunksize=CHUNK_SIZE,
                low_memory=False
            ):

                # Normalize column-name whitespace for analysis.
                chunk.columns = chunk.columns.str.strip()

                # Check schema consistency.
                current_schema = list(chunk.columns)

                if schema_reference is None:
                    schema_reference = current_schema
                elif current_schema != schema_reference:
                    schema_issues.append(file.name)

                # Record memory consumption.
                chunk_memory = chunk.memory_usage(
                    index=True,
                    deep=True
                ).sum()

                file_memory += chunk_memory
                max_chunk_memory = max(
                    max_chunk_memory, chunk_memory
                )

                rows = len(chunk)
                file_records += rows

                # Missing values.
                missing = chunk.isna().sum()

                for column, count in missing.items():
                    file_missing[column] = (
                        file_missing.get(column, 0) + int(count)
                    )

                # Infinite numerical values.
                numeric = chunk.select_dtypes(include=[np.number])

                for column in numeric.columns:
                    count = int(np.isinf(numeric[column]).sum())

                    file_infinite[column] = (
                        file_infinite.get(column, 0) + count
                    )

                # Attack label distribution.
                if "Label" in chunk.columns:

                    labels = (
                        chunk["Label"]
                        .fillna("<MISSING>")
                        .astype(str)
                        .str.strip()
                    )

                    counts = labels.value_counts()

                    for label, count in counts.items():
                        file_labels[label] = (
                            file_labels.get(label, 0) + int(count)
                        )

                # Exact duplicate detection using row fingerprints.
                row_hashes = pd.util.hash_pandas_object(
                    chunk,
                    index=False
                ).astype(str)

                before = connection.total_changes

                connection.executemany(
                    "INSERT OR IGNORE INTO row_hashes (hash) VALUES (?)",
                    [(value,) for value in row_hashes]
                )

                inserted = connection.total_changes - before

                file_duplicates += rows - inserted

                print(
                    f"\rRows processed: {file_records:,}",
                    end="",
                    flush=True
                )

        total_records += file_records
        total_duplicates += file_duplicates

        # Aggregate statistics.
        for column, count in file_missing.items():
            missing_counts[column] = (
                missing_counts.get(column, 0) + count
            )

        for column, count in file_infinite.items():
            infinite_counts[column] = (
                infinite_counts.get(column, 0) + count
            )

        for label, count in file_labels.items():
            class_counts[label] = (
                class_counts.get(label, 0) + count
            )

        summaries.append({
            "file": file.name,
            "size_mb": round(file_size, 2),
            "records": file_records,
            "duplicates": file_duplicates,
            "memory_mb_processed": round(
                file_memory / (1024 ** 2), 2
            ),
            "class_count": len(file_labels)
        })

        print(f"\nRecords: {file_records:,}")
        print(f"Duplicates: {file_duplicates:,}")
        print(f"Classes: {len(file_labels)}")

    # --------------------------------------------------
    # SAVE REPORTS
    # --------------------------------------------------

    pd.DataFrame(summaries).to_csv(
        REPORT_DIR / "dataset_summary.csv",
        index=False
    )

    pd.DataFrame(
        class_counts.items(),
        columns=["Label", "Count"]
    ).to_csv(
        REPORT_DIR / "class_distribution.csv",
        index=False
    )

    pd.DataFrame(
        missing_counts.items(),
        columns=["Column", "Missing_Count"]
    ).to_csv(
        REPORT_DIR / "missing_values.csv",
        index=False
    )

    pd.DataFrame(
        infinite_counts.items(),
        columns=["Column", "Infinite_Count"]
    ).to_csv(
        REPORT_DIR / "infinite_values.csv",
        index=False
    )

    # --------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------

    total_size = sum(
        item["size_mb"] for item in summaries
    )

    print("\n" + "=" * 70)
    print("FINAL DATASET SUMMARY")
    print("=" * 70)

    print(f"Files processed: {len(csv_files)}")
    print(f"Total records: {total_records:,}")
    print(f"Total size: {total_size:.2f} MB")
    print(f"Total duplicates within files: {total_duplicates:,}")

    print(
        f"Maximum chunk memory: "
        f"{max_chunk_memory / (1024 ** 2):.2f} MB"
    )

    print(f"Unique attack labels: {len(class_counts)}")

    print("\nATTACK CLASS DISTRIBUTION")

    for label, count in sorted(class_counts.items()):
        print(f"{label}: {count:,}")

    print("\nSCHEMA CHECK")

    if schema_issues:
        print("Schema differences detected:")
        for filename in schema_issues:
            print(filename)
    else:
        print("All files have matching normalized column names.")

    print(
        "\nTimestamp column:",
        "Present" if schema_reference and any(
            "timestamp" in column.lower()
            for column in schema_reference
        ) else "Not found"
    )

    print("\nReports saved to:", REPORT_DIR)

    print("\nInspection completed successfully.")


if __name__ == "__main__":
    inspect_dataset()

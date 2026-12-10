
from pathlib import Path
from collections import Counter, defaultdict
import hashlib
import sqlite3

import numpy as np
import pandas as pd


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "raw" / "cicids2017" / "MachineLearningCVE"
REPORT_DIR = ROOT / "reports" / "cicids2017"

CHUNK_SIZE = 50_000
LABEL_COLUMN = "Label"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = REPORT_DIR / "diagnostic_fingerprints.db"


# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def fingerprint_rows(frame):
    """
    Generate 64-bit Pandas fingerprints for rows.

    These are fingerprints, not byte-for-byte comparisons.
    Collision probability is extremely low, but non-zero.
    """

    return pd.util.hash_pandas_object(
        frame,
        index=False
    ).to_numpy(dtype="uint64")


def clean_columns(df):
    df.columns = df.columns.str.strip()
    return df


# --------------------------------------------------
# 1. ANOMALIES BY COLUMN, FILE AND LABEL
# --------------------------------------------------

def inspect_anomalies(csv_files):

    records = []

    for file_path in csv_files:

        print(f"[ANOMALY SCAN] {file_path.name}")

        for chunk in pd.read_csv(
            file_path,
            chunksize=CHUNK_SIZE,
            low_memory=False
        ):

            chunk = clean_columns(chunk)

            numeric_columns = chunk.select_dtypes(
                include=[np.number]
            ).columns

            for column in numeric_columns:

                missing_mask = chunk[column].isna()

                infinite_mask = pd.Series(
                    np.isinf(chunk[column].to_numpy()),
                    index=chunk.index
                )

                affected = missing_mask | infinite_mask

                if not affected.any():
                    continue

                grouped = (
                    chunk.loc[affected]
                    .assign(
                        _missing=missing_mask[affected],
                        _infinite=infinite_mask[affected]
                    )
                    .groupby(LABEL_COLUMN)
                    .agg(
                        affected_rows=(column, "size"),
                        missing_rows=("_missing", "sum"),
                        infinite_rows=("_infinite", "sum")
                    )
                    .reset_index()
                )

                for _, row in grouped.iterrows():

                    records.append({
                        "file": file_path.name,
                        "column": column,
                        "label": row[LABEL_COLUMN],
                        "affected_rows": int(row["affected_rows"]),
                        "missing_rows": int(row["missing_rows"]),
                        "infinite_rows": int(row["infinite_rows"])
                    })

    result = pd.DataFrame(records)

    output = REPORT_DIR / "anomaly_by_column.csv"
    result.to_csv(output, index=False)

    print(f"[SAVED] {output}")


# --------------------------------------------------
# 2. DUPLICATE DISTRIBUTION BY CLASS
# --------------------------------------------------

def inspect_duplicate_distribution(csv_files):

    records = []

    for file_path in csv_files:

        print(f"[DUPLICATE SCAN] {file_path.name}")

        seen = set()

        for chunk in pd.read_csv(
            file_path,
            chunksize=CHUNK_SIZE,
            low_memory=False
        ):

            chunk = clean_columns(chunk)

            hashes = fingerprint_rows(chunk)

            labels = chunk[LABEL_COLUMN].astype(str).to_numpy()

            for fingerprint, label in zip(hashes, labels):

                key = int(fingerprint)

                if key in seen:
                    records.append({
                        "file": file_path.name,
                        "label": label
                    })
                else:
                    seen.add(key)

    result = (
        pd.DataFrame(records)
        .groupby(["file", "label"])
        .size()
        .reset_index(name="duplicate_rows")
        if records else
        pd.DataFrame(columns=["file", "label", "duplicate_rows"])
    )

    output = REPORT_DIR / "duplicate_class_distribution.csv"
    result.to_csv(output, index=False)

    print(f"[SAVED] {output}")


# --------------------------------------------------
# 3. IDENTICAL FEATURES WITH DIFFERENT LABELS
# --------------------------------------------------

def inspect_duplicate_label_conflicts(csv_files):

    if DB_PATH.exists():
        DB_PATH.unlink()

    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE feature_labels (
            fingerprint TEXT NOT NULL,
            label TEXT NOT NULL,
            count INTEGER NOT NULL,
            PRIMARY KEY (fingerprint, label)
        )
    """)

    feature_columns = None

    for file_path in csv_files:

        print(f"[LABEL CONFLICT SCAN] {file_path.name}")

        for chunk in pd.read_csv(
            file_path,
            chunksize=CHUNK_SIZE,
            low_memory=False
        ):

            chunk = clean_columns(chunk)

            if feature_columns is None:
                feature_columns = [
                    column for column in chunk.columns
                    if column != LABEL_COLUMN
                ]

            features = chunk[feature_columns]

            hashes = fingerprint_rows(features)

            labels = chunk[LABEL_COLUMN].astype(str).to_numpy()

            batch_counts = Counter(
                (str(int(fingerprint)), label)
                for fingerprint, label in zip(hashes, labels)
            )

            cursor.executemany("""
                INSERT INTO feature_labels (
                    fingerprint, label, count
                )
                VALUES (?, ?, ?)
                ON CONFLICT(fingerprint, label)
                DO UPDATE SET count = count + excluded.count
            """, [
                (fingerprint, label, count)
                for (fingerprint, label), count in batch_counts.items()
            ])

        connection.commit()

    query = """
        SELECT
            fingerprint,
            COUNT(DISTINCT label) AS distinct_labels,
            SUM(count) AS total_rows,
            GROUP_CONCAT(label || ':' || count, ' | ') AS label_counts
        FROM feature_labels
        GROUP BY fingerprint
        HAVING COUNT(DISTINCT label) > 1
    """

    conflicts = pd.read_sql_query(query, connection)

    output = REPORT_DIR / "duplicate_label_conflicts.csv"
    conflicts.to_csv(output, index=False)

    connection.close()

    print(f"[SAVED] {output}")
    print(f"[CONFLICTING FEATURE VECTORS] {len(conflicts)}")


# --------------------------------------------------
# 4. ENCODING DIAGNOSTICS
# --------------------------------------------------

def inspect_encoding(csv_files):

    output = REPORT_DIR / "encoding_diagnostics.txt"

    with output.open("w", encoding="utf-8") as report:

        for file_path in csv_files:

            raw = file_path.read_bytes()

            replacement_count = raw.count(b"\xef\xbf\xbd")

            report.write(f"FILE: {file_path.name}\n")
            report.write(
                f"UTF-8 replacement character occurrences: "
                f"{replacement_count}\n"
            )

            if replacement_count:
                report.write(
                    "Evidence: literal EF BF BD byte sequence found.\n"
                )
            else:
                report.write(
                    "No literal EF BF BD byte sequence found.\n"
                )

            report.write("-" * 60 + "\n")

    print(f"[SAVED] {output}")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    csv_files = sorted(DATA_DIR.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in: {DATA_DIR}"
        )

    print(f"Found {len(csv_files)} CSV files.")
    print("Starting CICIDS2017 diagnostics...\n")

    inspect_anomalies(csv_files)

    inspect_duplicate_distribution(csv_files)

    inspect_duplicate_label_conflicts(csv_files)

    inspect_encoding(csv_files)

    print("\nAll diagnostic scans completed.")
    print(f"Reports directory: {REPORT_DIR}")


if __name__ == "__main__":
    main()

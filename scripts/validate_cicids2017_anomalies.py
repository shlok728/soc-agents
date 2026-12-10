
from pathlib import Path
import pandas as pd
import numpy as np
import sqlite3
import json

# ==================================================
# CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "cicids2017"
    / "MachineLearningCVE"
)

REPORT_DIR = PROJECT_ROOT / "reports" / "cicids2017"

CHUNK_SIZE = 50_000

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# SAFE ROW SERIALIZATION
# ==================================================

def serialize_row(row):
    """
    Convert a complete row into a deterministic JSON payload.

    Missing values, positive infinity and negative infinity
    receive distinct representations.
    """

    safe_values = []

    for value in row:

        if pd.isna(value):
            safe_values.append("<MISSING>")

        elif isinstance(value, (float, np.floating)):

            if np.isposinf(value):
                safe_values.append("<POS_INF>")

            elif np.isneginf(value):
                safe_values.append("<NEG_INF>")

            else:
                safe_values.append(float(value))

        elif isinstance(value, np.integer):
            safe_values.append(int(value))

        else:
            safe_values.append(value)

    return json.dumps(
        safe_values,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
        allow_nan=False
    ).encode("utf-8")


# ==================================================
# MAIN INVESTIGATION
# ==================================================

def investigate_anomalies():

    csv_files = sorted(DATASET_DIR.glob("*.csv"))

    if not csv_files:
        print("No CSV files found.")
        return

    anomaly_summary = []
    anomaly_by_label = {}
    anomaly_samples = []
    duplicate_results = []

    print("=" * 70)
    print("CICIDS2017 ANOMALY INVESTIGATION")
    print("=" * 70)

    db_path = REPORT_DIR / "exact_duplicate_validation.db"

    with sqlite3.connect(db_path) as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS exact_rows (
                payload BLOB PRIMARY KEY
            ) WITHOUT ROWID
        """)

        for file in csv_files:

            print(f"\nInvestigating: {file.name}")

            connection.execute("DELETE FROM exact_rows")

            file_missing = 0
            file_infinite = 0
            file_both = 0
            file_duplicates = 0
            file_records = 0

            for chunk in pd.read_csv(
                file,
                chunksize=CHUNK_SIZE,
                low_memory=False
            ):

                chunk.columns = chunk.columns.str.strip()

                rows = len(chunk)
                file_records += rows

                # ----------------------------------
                # MISSING VALUES
                # ----------------------------------

                missing_mask = chunk.isna()

                row_missing = missing_mask.any(axis=1)

                # ----------------------------------
                # INFINITE VALUES
                # ----------------------------------

                numeric = chunk.select_dtypes(
                    include=[np.number]
                )

                if len(numeric.columns):

                    infinite_mask = pd.DataFrame(
                        np.isinf(numeric),
                        index=numeric.index,
                        columns=numeric.columns
                    )

                    row_infinite = infinite_mask.any(axis=1)

                else:
                    infinite_mask = pd.DataFrame(index=chunk.index)
                    row_infinite = pd.Series(
                        False,
                        index=chunk.index
                    )

                file_missing += int(row_missing.sum())
                file_infinite += int(row_infinite.sum())

                both = row_missing & row_infinite
                file_both += int(both.sum())

                affected = row_missing | row_infinite

                # ----------------------------------
                # ANOMALIES BY LABEL
                # ----------------------------------

                if "Label" in chunk.columns:

                    labels = (
                        chunk["Label"]
                        .fillna("<MISSING>")
                        .astype(str)
                        .str.strip()
                    )

                    affected_labels = labels[affected]

                    for label in affected_labels.unique():

                        label_mask = labels == label
                        key = (file.name, label)

                        if key not in anomaly_by_label:

                            anomaly_by_label[key] = {
                                "missing_rows": 0,
                                "infinite_rows": 0,
                                "both": 0
                            }

                        anomaly_by_label[key]["missing_rows"] += int(
                            (row_missing & label_mask).sum()
                        )

                        anomaly_by_label[key]["infinite_rows"] += int(
                            (row_infinite & label_mask).sum()
                        )

                        anomaly_by_label[key]["both"] += int(
                            (both & label_mask).sum()
                        )

                # ----------------------------------
                # ANOMALY SAMPLES
                # ----------------------------------

                sample_indices = np.flatnonzero(
                    affected.to_numpy()
                )

                for idx in sample_indices[:20]:

                    row = chunk.iloc[idx]

                    missing_columns = missing_mask.columns[
                        missing_mask.iloc[idx].to_numpy()
                    ].tolist()

                    infinite_columns = infinite_mask.columns[
                        infinite_mask.iloc[idx].to_numpy()
                    ].tolist()

                    anomaly_samples.append({
                        "file": file.name,
                        "row_in_file": (
                            file_records - rows + idx + 2
                        ),
                        "label": row.get("Label", ""),
                        "missing_columns": ",".join(
                            missing_columns
                        ),
                        "infinite_columns": ",".join(
                            infinite_columns
                        )
                    })

                # ----------------------------------
                # EXACT DUPLICATE VERIFICATION
                # ----------------------------------

                for row in chunk.itertuples(
                    index=False,
                    name=None
                ):

                    payload = serialize_row(row)

                    cursor = connection.execute(
                        """
                        INSERT OR IGNORE INTO exact_rows(payload)
                        VALUES (?)
                        """,
                        (payload,)
                    )

                    if cursor.rowcount == 0:
                        file_duplicates += 1

                print(
                    f"\rRows investigated: {file_records:,}",
                    end="",
                    flush=True
                )

            # ----------------------------------
            # FILE RESULTS
            # ----------------------------------

            anomaly_summary.append({
                "file": file.name,
                "records": file_records,
                "rows_with_missing": file_missing,
                "rows_with_infinite": file_infinite,
                "rows_with_both": file_both,
                "exact_duplicates": file_duplicates
            })

            duplicate_results.append({
                "file": file.name,
                "records": file_records,
                "exact_duplicates": file_duplicates
            })

            print(f"\nMissing rows: {file_missing:,}")
            print(f"Infinite rows: {file_infinite:,}")
            print(f"Rows with both: {file_both:,}")
            print(f"Exact duplicates: {file_duplicates:,}")

    # ==================================================
    # LABEL ENCODING INVESTIGATION
    # ==================================================

    encoding_file = REPORT_DIR / "label_encoding.txt"

    with open(
        encoding_file,
        "w",
        encoding="utf-8"
    ) as output:

        for file in csv_files:

            output.write(f"\nFILE: {file.name}\n")

            with open(file, "rb") as raw_file:

                for line_number, line in enumerate(
                    raw_file,
                    start=1
                ):

                    if b"Web Attack" in line:

                        decoded = line.decode(
                            "utf-8",
                            errors="replace"
                        )

                        output.write(
                            f"Line: {line_number}\n"
                            f"Raw bytes: {line.hex()}\n"
                            f"Decoded: {decoded}"
                        )

                        break

    # ==================================================
    # SAVE REPORTS
    # ==================================================

    pd.DataFrame(anomaly_summary).to_csv(
        REPORT_DIR / "anomaly_summary.csv",
        index=False
    )

    pd.DataFrame(anomaly_samples).to_csv(
        REPORT_DIR / "anomaly_samples.csv",
        index=False
    )

    pd.DataFrame([
        {
            "file": file,
            "label": label,
            **counts
        }
        for (file, label), counts in anomaly_by_label.items()
    ]).to_csv(
        REPORT_DIR / "anomaly_by_label.csv",
        index=False
    )

    pd.DataFrame(duplicate_results).to_csv(
        REPORT_DIR / "duplicate_validation.csv",
        index=False
    )

    # ==================================================
    # FINAL SUMMARY
    # ==================================================

    print("\n" + "=" * 70)
    print("ANOMALY INVESTIGATION COMPLETED")
    print("=" * 70)

    print("Files investigated:", len(csv_files))

    print(
        "Total exact duplicates:",
        sum(
            item["exact_duplicates"]
            for item in duplicate_results
        )
    )

    print("\nReports saved to:")
    print(REPORT_DIR)


if __name__ == "__main__":
    investigate_anomalies()

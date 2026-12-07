"""Create nested MSRVTT galleries and one fixed query CSV for latency tests.

Run from the repository root:
    python scripts/prepare_msrvtt_gallery_splits.py

Use each gallery CSV as --val_csv, and the same latency query CSV as
--timing_queries_csv with --do_eval --timing_log. Do not use these subsets
for the main full-gallery accuracy table or to change the training split.
"""

import argparse
import csv
import hashlib
import io
import json
import random
from pathlib import Path


DEFAULT_DATA = Path(__file__).resolve().parents[1] / "datasets/MSRVTT/msrvtt_data"
REQUIRED_COLUMNS = {"key", "vid_key", "video_id", "sentence"}


def csv_bytes(columns, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def prepare_splits(input_csv, output_dir=None, sizes=(100, 500, 1000),
                   seed=42, query_count=100):
    input_csv = Path(input_csv)
    output_dir = Path(output_dir) if output_dir is not None else input_csv.parent
    if not sizes or len(set(sizes)) != len(sizes) or any(size < 1 for size in sizes):
        raise ValueError("Gallery sizes must be distinct positive integers.")
    sizes = sorted(sizes)
    if not 1 <= query_count <= sizes[0]:
        raise ValueError("query_count must be between 1 and the smallest gallery size.")
    source_bytes = input_csv.read_bytes()
    reader = csv.DictReader(io.StringIO(source_bytes.decode("utf-8-sig"), newline=""))
    columns = reader.fieldnames or []
    if len(set(columns)) != len(columns) or not REQUIRED_COLUMNS.issubset(columns):
        raise ValueError("Input CSV needs unique key, vid_key, video_id and sentence columns.")
    rows = list(reader)
    if len(rows) < sizes[-1]:
        raise ValueError(f"Requested {sizes[-1]} videos, but the source has only {len(rows)} rows.")
    for index, row in enumerate(rows, 2):
        if None in row or any(not isinstance(row.get(col), str) or not row[col].strip()
                              for col in columns):
            raise ValueError(f"Missing/invalid CSV value at line {index}.")
    for column in ("key", "video_id"):
        if len({row[column] for row in rows}) != len(rows):
            raise ValueError(f"Expected one original query per video and unique {column} values.")

    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    payloads = {}
    galleries = []
    for size in sizes:
        # Use a single shuffled permutation for nested membership, but preserve
        # source order in each file (IDs, captions and modality alignment stay intact).
        selected = [rows[index] for index in sorted(order[:size])]
        filename = f"{input_csv.stem}_gallery_{size}_seed{seed}.csv"
        content = csv_bytes(columns, selected)
        payloads[filename] = content
        galleries.append({
            "size": size, "file": filename,
            "csv_sha256": hashlib.sha256(content).hexdigest(),
            "query_ids": [row["key"] for row in selected],
            "video_ids": [row["video_id"] for row in selected],
        })

    common_queries = [rows[index] for index in sorted(order[:query_count])]
    query_filename = f"{input_csv.stem}_latency_queries_{query_count}_seed{seed}.csv"
    payloads[query_filename] = csv_bytes(columns, common_queries)
    manifest = {
        "source_file": input_csv.name,
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "source_rows": len(rows), "seed": seed, "query_count": query_count,
        "sampling": "random.Random(seed).shuffle once; nested prefixes; source-order CSVs",
        "galleries": galleries,
        "timing_queries_csv": query_filename,
        "timing_query_ids": [row["key"] for row in common_queries],
        "notes": [
            "All measured queries and their target videos occur in every gallery.",
            "Keep this query CSV fixed for single-query and multi-query at every gallery size.",
            "Original key, vid_key, video_id, sentence and additional columns are preserved.",
            "Gallery encoding/loading is not part of retrieval latency in timing mode.",
            "These subset metrics are not the standard full-test accuracy results.",
        ],
    }
    manifest_filename = f"{input_csv.stem}_gallery_manifest_seed{seed}.json"
    payloads[manifest_filename] = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")

    # Validate the entire output set before writing anything. Re-running the
    # same command is safe; different contents require a new directory/seed.
    for filename, content in payloads.items():
        path = output_dir / filename
        if path.resolve() == input_csv.resolve():
            raise ValueError("An output must not overwrite the source CSV.")
        if path.exists() and path.read_bytes() != content:
            raise FileExistsError(f"Refusing to overwrite a different existing file: {path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, content in payloads.items():
        path = output_dir / filename
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(content)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input_csv", type=Path, default=DEFAULT_DATA / "MSRVTT_JSFUSION_test.csv")
    parser.add_argument("--output_dir", type=Path, default=None, help="Defaults to the source CSV directory.")
    parser.add_argument("--sizes", type=int, nargs="+", default=[100, 500, 1000])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--query_count", type=int, default=100)
    args = parser.parse_args()
    manifest = prepare_splits(args.input_csv, args.output_dir, args.sizes, args.seed, args.query_count)
    directory = args.output_dir or args.input_csv.parent
    for item in manifest["galleries"]:
        print(f"Gallery {item['size']} videos: {directory / item['file']}")
    print(f"Fixed {manifest['query_count']} timing queries: {directory / manifest['timing_queries_csv']}")
    print(f"Manifest: {directory / (args.input_csv.stem + '_gallery_manifest_seed' + str(args.seed) + '.json')}")


if __name__ == "__main__":
    main()

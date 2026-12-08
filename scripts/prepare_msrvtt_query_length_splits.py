"""Split original MSRVTT queries into Short / Medium / Long by word count.

Defaults: Short <=5 words, Medium 6-10 words, Long >=11 words.
Word count is len(sentence.split()), with punctuation attached to words.
Group sizes follow the data; no forced 250/500/250 allocation or random seed.
Each exported CSV retains source row order and all original columns/values.

These are QUERY GROUPS, not smaller galleries. Evaluate against the complete
test gallery first, then group each query's ground-truth rank by these keys.
Do not pass these CSVs as --val_csv for the query-length accuracy table.
"""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path


DEFAULT_INPUT = (
    Path(__file__).resolve().parents[1]
    / "datasets/MSRVTT/msrvtt_data/MSRVTT_JSFUSION_test.csv"
)


def csv_bytes(columns, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def prepare_splits(input_csv, output_dir=None, short_max_words=5, medium_max_words=10,
                   overwrite=False):
    if short_max_words < 1 or medium_max_words <= short_max_words:
        raise ValueError("Word limits must satisfy 1 <= short_max_words < medium_max_words.")
    source = Path(input_csv)
    directory = Path(output_dir) if output_dir is not None else source.parent
    original_bytes = source.read_bytes()
    reader = csv.DictReader(io.StringIO(original_bytes.decode("utf-8-sig"), newline=""))
    columns = reader.fieldnames or []
    required = {"key", "vid_key", "video_id", "sentence"}
    if len(set(columns)) != len(columns) or not required.issubset(columns):
        raise ValueError("CSV needs unique key, vid_key, video_id and sentence column names.")
    rows = list(reader)
    if not rows:
        raise ValueError("The original query CSV is empty.")
    for number, row in enumerate(rows, 2):
        if (None in row or any(not isinstance(row.get(col), str) for col in columns)
                or any(not row[col].strip() for col in required)):
            raise ValueError(f"Invalid/missing CSV value at line {number}.")
    if len({row["key"] for row in rows}) != len(rows):
        raise ValueError("Original query keys must be unique.")
    n = len(rows)
    lengths = [len(row["sentence"].split()) for row in rows]
    payloads, groups = {}, []
    rules = [
        ("short", 1, short_max_words),
        ("medium", short_max_words + 1, medium_max_words),
        ("long", medium_max_words + 1, None),
    ]
    for name, minimum, maximum in rules:
        selected = [
            index for index, length in enumerate(lengths)
            if length >= minimum and (maximum is None or length <= maximum)
        ]
        filename = f"{source.stem}_query_length_{name}.csv"
        content = csv_bytes(columns, [rows[index] for index in selected])
        payloads[filename] = content
        group_lengths = [lengths[index] for index in selected]
        groups.append({
            "group": name, "file": filename, "count": len(selected),
            "rule_min_words": minimum, "rule_max_words": maximum,
            "min_words": min(group_lengths) if group_lengths else None,
            "max_words": max(group_lengths) if group_lengths else None,
            "mean_words": sum(group_lengths) / len(group_lengths) if group_lengths else None,
            "weight_in_overall": len(selected) / n,
            "csv_sha256": hashlib.sha256(content).hexdigest(),
            "query_ids": [rows[index]["key"] for index in selected],
        })
    manifest = {
        "source_file": source.name,
        "source_sha256": hashlib.sha256(original_bytes).hexdigest(),
        "source_queries": n,
        "word_count": "len(original_sentence.split()); whitespace-separated words",
        "classification": "fixed word-count thresholds, not quantiles",
        "thresholds": {"short_max_words": short_max_words, "medium_max_words": medium_max_words},
        "export_row_order": "original CSV row order",
        "seed": None,
        "groups": groups,
        "notes": [
            "Partition original queries, never generated augmentations; no random sampling.",
            "Equal-length queries always belong to the same group; thresholds are disjoint.",
            "Keep the same membership for Original, without-KG and with-KG, and all training seeds.",
            "Evaluate all original queries against the full gallery, then filter ranks by group.",
            "Group R@1 = 100 * count(gt_rank == 1 in group) / group count.",
            "Contribution (percentage points) = group R@1 * weight_in_overall.",
            "Sum the three contributions to obtain Overall R@1.",
        ],
    }
    manifest_name = f"{source.stem}_query_length_manifest.json"
    payloads[manifest_name] = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    for filename, content in payloads.items():
        path = directory / filename
        if path.resolve() == source.resolve():
            raise ValueError("An output must not overwrite the original CSV.")
        if path.exists() and path.read_bytes() != content and not overwrite:
            raise FileExistsError(
                f"Refusing to overwrite a different existing file: {path}. "
                "Use --overwrite only to replace previous generated query-length files."
            )
    directory.mkdir(parents=True, exist_ok=True)
    for filename, content in payloads.items():
        path = directory / filename
        if not path.exists() or (overwrite and path.read_bytes() != content):
            with path.open("wb" if overwrite else "xb") as stream:
                stream.write(content)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input_csv", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output_dir", type=Path, default=None, help="Defaults to the source CSV directory.")
    parser.add_argument("--short_max_words", type=int, default=5)
    parser.add_argument("--medium_max_words", type=int, default=10)
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace the generated Short/Medium/Long CSVs and manifest only.")
    args = parser.parse_args()
    manifest = prepare_splits(
        args.input_csv, args.output_dir, args.short_max_words, args.medium_max_words, args.overwrite,
    )
    directory = args.output_dir or args.input_csv.parent
    for group in manifest["groups"]:
        word_range = f"{group['min_words']}-{group['max_words']}" if group["count"] else "empty"
        print(
            f"{group['group'].title()}: {group['count']} queries, "
            f"{word_range} words -> {directory / group['file']}"
        )
    print(f"Manifest: {directory / (args.input_csv.stem + '_query_length_manifest.json')}")
    print("Use the full test gallery for the accuracy table; these CSVs only define query groups.")


if __name__ == "__main__":
    main()

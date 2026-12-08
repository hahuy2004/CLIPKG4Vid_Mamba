"""EX07: hold out validation videos from Train-9k, never from Test-1k-A.

Creates EX07/train_8500.csv, val_500.csv, test_1000.csv and a split manifest.
All annotations and frame/narration assets are assigned by video ID.
The existing training loader filters the shared MSRVTT_data.json by train CSV
video IDs, including when --expand_msrvtt_sentences is enabled.

Validation uses one fixed original caption per video, like the JSFUSION test
protocol. The remaining captions of held-out videos are not used for training.
Keep this split fixed across training seeds and hyperparameter trials.
"""

import argparse
import csv
import hashlib
import io
import json
import random
from collections import defaultdict
from pathlib import Path


DEFAULT_DATA = Path(__file__).resolve().parents[1] / "datasets/MSRVTT/msrvtt_data"


def read_csv(path):
    content = Path(path).read_bytes()
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""))
    columns = reader.fieldnames or []
    if len(set(columns)) != len(columns) or "video_id" not in columns:
        raise ValueError(f"CSV needs unique column names including video_id: {path}")
    rows = list(reader)
    if not rows:
        raise ValueError(f"CSV is empty: {path}")
    for number, row in enumerate(rows, 2):
        if (None in row or any(not isinstance(row.get(col), str) for col in columns)
                or not row["video_id"].strip()):
            raise ValueError(f"Invalid CSV row {number}: {path}")
    ids = [row["video_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Expected one row per video, but duplicate video_id found: {path}")
    return content, columns, rows


def csv_bytes(columns, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def prepare_split(train_csv, test_csv, captions_json, output_dir, val_size=500, split_seed=42):
    train_bytes, train_columns, train_rows = read_csv(train_csv)
    test_bytes, test_columns, test_rows = read_csv(test_csv)
    if not {"key", "vid_key", "sentence"}.issubset(test_columns):
        raise ValueError("Test CSV must be the original JSFUSION query CSV.")
    if any(not row["sentence"].strip() for row in test_rows):
        raise ValueError("Test CSV contains an empty original query.")
    if len({row["key"] for row in test_rows}) != len(test_rows):
        raise ValueError("Test CSV query keys must be unique.")
    train_ids = [row["video_id"] for row in train_rows]
    test_ids = [row["video_id"] for row in test_rows]
    if set(train_ids) & set(test_ids):
        raise ValueError("Original Train-9k and Test-1k overlap; stop before splitting.")
    if not 1 <= val_size < len(train_ids):
        raise ValueError("val_size must be positive and smaller than the training video count.")

    annotation_bytes = Path(captions_json).read_bytes()
    annotations = json.loads(annotation_bytes.decode("utf-8-sig"))
    sentences = annotations.get("sentences")
    if not isinstance(sentences, list):
        raise ValueError("MSRVTT_data.json must contain a sentences list.")
    by_video = defaultdict(list)
    for item in sentences:
        if (not isinstance(item, dict) or not isinstance(item.get("video_id"), str)
                or not isinstance(item.get("caption"), str) or not item["caption"].strip()):
            raise ValueError("Invalid video/caption record in annotation JSON.")
        by_video[item["video_id"]].append(item)
    missing = [vid for vid in train_ids + test_ids if vid not in by_video]
    if missing:
        raise ValueError(f"Missing captions for {len(missing)} videos, for example {missing[0]}.")

    held_out = set(random.Random(split_seed).sample(train_ids, val_size))
    remaining_rows = [row for row in train_rows if row["video_id"] not in held_out]
    validation_ids = [vid for vid in train_ids if vid in held_out]
    remaining_ids = [row["video_id"] for row in remaining_rows]
    validation_rows = []
    selected_annotations = []
    for index, video_id in enumerate(validation_ids):
        # One caption is used for validation retrieval, but ALL captions for
        # this video remain in the held-out split and outside training.
        item = by_video[video_id][0]
        validation_rows.append({
            "key": f"val{index}", "vid_key": "msr" + video_id.removeprefix("video"),
            "video_id": video_id, "sentence": item["caption"],
        })
        selected_annotations.append({
            "video_id": video_id, "sen_id": item.get("sen_id"), "caption": item["caption"],
        })

    groups = [
        ("train", remaining_ids, f"train_{len(remaining_ids)}.csv",
         csv_bytes(train_columns, remaining_rows)),
        ("validation", validation_ids, f"val_{len(validation_ids)}.csv",
         csv_bytes(["key", "vid_key", "video_id", "sentence"], validation_rows)),
        ("test", test_ids, f"test_{len(test_ids)}.csv", test_bytes),
    ]
    payloads = {filename: content for _, _, filename, content in groups}
    manifest = {
        "experiment": "EX07", "split_seed": split_seed,
        "sampling": "random.Random(split_seed).sample on Train-9k video IDs; source-order exports",
        "source_files": {
            "train": {"file": Path(train_csv).name, "sha256": hashlib.sha256(train_bytes).hexdigest()},
            "test": {"file": Path(test_csv).name, "sha256": hashlib.sha256(test_bytes).hexdigest()},
            "captions": {"file": Path(captions_json).name, "sha256": hashlib.sha256(annotation_bytes).hexdigest()},
        },
        "splits": {
            name: {
                "file": filename, "video_count": len(ids), "video_ids": ids,
                "all_caption_count": sum(len(by_video[vid]) for vid in ids),
                "csv_sha256": hashlib.sha256(content).hexdigest(),
            }
            for name, ids, filename, content in groups
        },
        "validation_caption_selection": "first caption per video in annotation JSON source order",
        "validation_queries": selected_annotations,
        "notes": [
            "Test-1k-A CSV is copied byte-for-byte and is never sampled for validation.",
            "Train and validation partition the original Train-9k by video ID; all splits are disjoint.",
            "All captions/frames/narrations of the same video belong to the same split.",
            "Do not move/copy assets: shared frames/narration paths are indexed only by split video IDs.",
            "With --expand_msrvtt_sentences, only captions belonging to train CSV IDs enter training.",
            "During training use --val_csv val_500.csv; use test_1000.csv only for final --do_eval.",
            "Keep the split fixed across training seeds (e.g. 42/43/44) and all tuning trials.",
            "Retrain from pretrained initialization; a previous Train-9k model has already seen validation videos.",
        ],
    }
    payloads["split_manifest.json"] = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    output_dir = Path(output_dir)
    protected = {Path(p).resolve() for p in (train_csv, test_csv, captions_json)}
    for filename, content in payloads.items():
        path = output_dir / filename
        if path.resolve() in protected:
            raise ValueError(f"Output would overwrite an original input: {path}")
        if path.exists() and path.read_bytes() != content:
            raise FileExistsError(f"Refusing to overwrite a different existing split: {path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, content in payloads.items():
        path = output_dir / filename
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(content)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train_csv", type=Path, default=DEFAULT_DATA / "MSRVTT_train.9k.csv")
    parser.add_argument("--test_csv", type=Path, default=DEFAULT_DATA / "MSRVTT_JSFUSION_test.csv")
    parser.add_argument("--captions_json", type=Path, default=DEFAULT_DATA / "MSRVTT_data.json")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_DATA / "EX07")
    parser.add_argument("--val_size", type=int, default=500)
    parser.add_argument("--split_seed", type=int, default=42)
    args = parser.parse_args()
    manifest = prepare_split(
        args.train_csv, args.test_csv, args.captions_json, args.output_dir,
        args.val_size, args.split_seed,
    )
    for name, group in manifest["splits"].items():
        print(
            f"{name}: {group['video_count']} videos, "
            f"{group['all_caption_count']} assigned captions -> {args.output_dir / group['file']}"
        )
    print(f"Manifest: {args.output_dir / 'split_manifest.json'}")
    print("Train/validation/test are disjoint by video ID. Test CSV is unchanged.")


if __name__ == "__main__":
    main()

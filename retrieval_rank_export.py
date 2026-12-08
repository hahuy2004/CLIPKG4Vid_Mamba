"""Export paired MSRVTT ground-truth ranks from normal batched evaluation.

No model inference, timing or GPT requests are performed here. The caller must
provide the final fused/normalized score matrix used for retrieval metrics.
"""

import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np


def rank_output_path(args):
    path = Path(args.save_ranks_path)
    return path if path.is_absolute() else Path(args.output_dir) / path


def validate_rank_export(args):
    """Reject output collisions and invalid pairing inputs before model loading."""
    output = rank_output_path(args).resolve()
    protected = {
        Path(value).resolve() for name in (
            "load_path", "init_model", "resume_model", "train_csv", "val_csv",
            "data_path", "narration_path", "aug_json_path",
        ) if (value := getattr(args, name, None))
    }
    protected.add((Path(args.output_dir) / "log.txt").resolve())
    if output in protected:
        raise ValueError("Rank JSON must not overwrite a model, input data or log.txt.")
    if getattr(args, "save_jsons", False):
        predictions = Path(args.save_jsons_path)
        if not predictions.is_absolute():
            predictions = Path(args.output_dir) / predictions
        if output == predictions.resolve():
            raise ValueError("--save_ranks_path and --save_jsons_path must differ.")
    with open(args.val_csv, encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        names = reader.fieldnames or []
        if len(set(names)) != len(names) or not {"key", "video_id", "sentence"}.issubset(names):
            raise ValueError("MSRVTT rank export needs CSV key, video_id and sentence columns.")
        rows = list(reader)
    if not rows or any(not all(isinstance(row.get(k), str) and row[k].strip()
                               for k in ("key", "video_id", "sentence")) for row in rows):
        raise ValueError("Rank export needs nonempty original queries and explicit IDs.")
    if any(len({row[key] for row in rows}) != len(rows) for key in ("key", "video_id")):
        raise ValueError("This exporter requires unique query keys and one original query per MSRVTT video.")
    if args.aug_json_path is not None:
        if args.fqs_k < 1:
            raise ValueError("Augmented rank export requires --fqs_k >= 1.")
        with open(args.aug_json_path, encoding="utf-8-sig") as stream:
            data = json.load(stream)
        for row in rows:
            group = data.get(row["video_id"], {}) if isinstance(data, dict) else {}
            matches = [item for item in group.values()
                       if isinstance(item, dict) and item.get("original") == row["sentence"]] \
                if isinstance(group, dict) else []
            variants = matches[0].get("augment") if matches else None
            if (not isinstance(variants, list) or len(variants) < args.fqs_k
                    or any(not isinstance(text, str) or not text.strip()
                           for text in variants[:args.fqs_k])):
                raise ValueError(
                    f"Missing exact original/augmentation budget for {row['key']}/{row['video_id']}; "
                    "silent original/first-caption fallback is not accepted for paired analysis."
                )


def export_retrieval_ranks(args, dataset, score_matrix, reported_r1, reported_r5):
    """Return (path, report); preserve one rank per original query, not per variant."""
    data = getattr(dataset, "data", None)
    if data is None or not {"key", "video_id", "sentence"}.issubset(data.columns):
        raise ValueError("Rank export requires the MSRVTT original-query dataframe.")
    records = data.to_dict("records")
    if not records:
        raise ValueError("No original queries to export.")
    if any(not isinstance(row["sentence"], str) or not row["sentence"].strip() for row in records):
        raise ValueError("Rank export requires nonempty original-caption strings.")
    for field in ("key", "video_id"):
        if len({str(row[field]) for row in records}) != len(records):
            raise ValueError(f"Rank export requires unique original {field} values.")
    gallery_ids = [str(vid) for vid in getattr(dataset, "video_ids", [])]
    if (len(set(gallery_ids)) != len(gallery_ids)
            or set(gallery_ids) != {str(row["video_id"]) for row in records}):
        raise ValueError("Cannot map gallery score columns to unique original video IDs.")
    scores = np.asarray(score_matrix)
    if scores.shape != (len(records), len(gallery_ids)) or not np.isfinite(scores).all():
        raise ValueError("Expected finite final scores with one row per original query and one column per video.")
    order = np.argsort(-scores, axis=1, kind="stable")
    columns = {vid: index for index, vid in enumerate(gallery_ids)}
    queries, ranks = [], []
    tied_queries = 0
    for index, row in enumerate(records):
        video_id = str(row["video_id"])
        target = columns[video_id]
        rank = int(np.flatnonzero(order[index] == target)[0]) + 1
        ties = int(np.count_nonzero(scores[index] == scores[index, target]))
        tied_queries += ties > 1
        ranks.append(rank)
        queries.append({
            "query_id": str(row["key"]), "video_id": video_id, "cap_id": "cap_1",
            "original": str(row["sentence"]), "gt_rank": rank,
            "hit_at_1": rank <= 1, "hit_at_5": rank <= 5, "hit_at_10": rank <= 10,
            "gt_score_ties": ties, "top5": [gallery_ids[int(i)] for i in order[index, :5]],
        })
    ranks = np.asarray(ranks)
    metrics = {
        "R1": float((ranks <= 1).mean() * 100),
        "R5": float((ranks <= 5).mean() * 100),
        "R10": float((ranks <= 10).mean() * 100),
        "MdR": float(np.median(ranks)), "MnR": float(ranks.mean()),
    }
    config_names = (
        "seed", "datatype", "load_path", "val_csv", "pretrained_clip_name",
        "sim_header", "co_attention_block", "max_words", "max_frames",
        "slice_framepos", "eval_frame_order", "video_data_type", "nucleus_P",
        "temperature", "hard_negative_loss_factor", "hard_negative_selection_factor",
        "hard_negative_weighting", "batch_size_val", "aug_json_path",
    )
    config = {name: getattr(args, name, None) for name in config_names}
    config.update(
        fqs_k=args.fqs_k if args.aug_json_path is not None else 0,
        aggregation_strategy=args.aggregation_strategy if args.aug_json_path is not None else None,
    )
    hashes = {
        name: hashlib.sha256(Path(value).read_bytes()).hexdigest()
        for name in ("val_csv", "aug_json_path") if (value := getattr(args, name, None))
    }
    report = {
        "schema_version": 1, "evaluation_mode": "batched_without_timing",
        "direction": "text_to_video",
        "method": "original" if args.aug_json_path is None else "multi_query",
        "config": config, "input_sha256": hashes,
        "score_source": "final T2V scores after the same fusion/z-score used by get_score",
        "rank_base": 1, "tie_policy": "stable gallery column order",
        "queries_with_gt_score_ties": int(tied_queries),
        "metrics": metrics, "reported_metrics": {"R1": float(reported_r1), "R5": float(reported_r5)},
        "rank_metrics_match_reported": bool(
            np.isclose(metrics["R1"], reported_r1) and np.isclose(metrics["R5"], reported_r5)
        ),
        "gallery_ids": gallery_ids, "queries": queries,
        "notes": [
            "Join different methods by query_id and verify video_id and original text.",
            "One result per original query; multi-query rank is after fusion of all selected variants.",
            "KG provenance cannot be inferred from a filename; verify the generation settings separately.",
            "Config contains retrieval arguments, not the GPT decoding configuration.",
            "Legacy compute_metrics handles equal scores differently; inspect any mismatch warning.",
        ],
    }
    path = rank_output_path(args)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return str(path), report

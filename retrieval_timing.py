"""Single-original-query latency evaluation with a pre-encoded gallery.

Opt-in only: the existing batched evaluation/training paths are unchanged.
The existing dataset-global z-score needs a calibration pass outside timers.
Per-query service latency is text encoding/matching + fusion/ranking, not a
batch runtime divided by the batch size.
"""

import csv
import json
import logging
from pathlib import Path

import numpy as np
import torch

from preprocess.query_generator.aggregator import Aggregator
from preprocess.query_generator.timing_utils import TimingReport, measure, query_label


logger = logging.getLogger("logger")


def query_identities(dataset):
    """Map every loader row to a real video/caption; no synthetic gallery IDs."""
    identities, counts = [], {}
    data = getattr(dataset, "data", None)
    for index in range(len(dataset)):
        if hasattr(data, "columns") and "video_id" in data.columns:
            row = data.iloc[index]
            video_id = str(row["video_id"])
            original = str(row["sentence"])
            query_id = str(row["key"]) if "key" in data.columns else str(index)
        elif hasattr(dataset, "sentences_dict"):
            video_id, original = dataset.sentences_dict[index]
            query_id = str(index)
        elif hasattr(dataset, "iter2video_pairs_dict"):
            video_id, sub_id = dataset.iter2video_pairs_dict[index]
            original = dataset.query_dict[video_id]["text"][sub_id]
            query_id = str(index)
        else:
            raise ValueError("Timing evaluation needs explicit dataset video/query IDs.")
        video_id = str(video_id)
        counts[video_id] = counts.get(video_id, 0) + 1
        identities.append({
            "video_id": video_id, "cap_id": f"cap_{counts[video_id]}",
            "query_id": query_id, "original": original,
        })
    return identities


def select_query_indices(identities, args):
    """Fix measured queries independently of gallery size, preserving CSV order."""
    query_csv = getattr(args, "timing_queries_csv", None)
    limit = getattr(args, "timing_max_queries", None)
    if query_csv:
        if limit is not None:
            raise ValueError("Use --timing_queries_csv or --timing_max_queries, not both.")
        with open(query_csv, encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not {"key", "video_id", "sentence"}.issubset(reader.fieldnames or []):
                raise ValueError("Timing query CSV needs key, video_id and sentence columns.")
            requested = list(reader)
        if not requested:
            raise ValueError("Timing query CSV is empty.")
        lookup = {item["query_id"]: index for index, item in enumerate(identities)}
        if len(lookup) != len(identities):
            raise ValueError("Gallery CSV query keys must be unique for fixed-query timing.")
        indices, seen = [], set()
        for row in requested:
            key = row.get("key")
            if key in seen:
                raise ValueError(f"Duplicate key in timing query CSV: {key}")
            if key not in lookup:
                raise ValueError(f"Timing query {key!r} is missing from the gallery CSV.")
            index = lookup[key]
            identity = identities[index]
            if row.get("video_id") != identity["video_id"] or row.get("sentence") != identity["original"]:
                raise ValueError(f"Timing query identity/caption differs from gallery CSV: {key}")
            seen.add(key)
            indices.append(index)
        return indices
    indices = list(range(len(identities)))
    if limit is not None and limit < len(indices):
        rng = np.random.default_rng(args.seed)
        indices = sorted(rng.choice(len(indices), limit, replace=False).tolist())
    return indices


def aggregate_views(tv, tn, augmented, strategy):
    if not augmented:
        return tv[0], tn[0]
    aggregator = Aggregator(strategy=strategy)
    # (variants, videos) -> (variants, one original query, videos).
    return (aggregator.aggregate(tv[:, None, :])[0],
            aggregator.aggregate(tn[:, None, :])[0])


def validate_augmentations(dataset, identities, indices, k):
    """Do not benchmark dataloader's silent first-caption/original fallback."""
    data = getattr(dataset, "aug_data", None)
    if not isinstance(data, dict):
        raise ValueError("Timing augmented retrieval requires a loaded, standardized augmentation JSON.")
    for index in indices:
        identity = identities[index]
        group = data.get(identity["video_id"], {})
        if not isinstance(group, dict):
            raise ValueError("Augmentation JSON must contain caption dictionaries.")
        matches = [payload for payload in group.values()
                   if isinstance(payload, dict) and payload.get("original") == identity["original"]]
        if not matches or not isinstance(matches[0].get("augment"), list) or len(matches[0]["augment"]) < k:
            raise ValueError(
                f"Missing matching query or selected budget for "
                f"{identity['video_id']}/{identity['cap_id']}. "
                "Provide augmentations for every measured original query; "
                "first-caption fallback is not accepted for latency reporting."
            )


def tokenize_query(dataset, identity, augmented, k):
    """Use the same CLIP tokenization/truncation/padding as the three loaders."""
    texts = [identity["original"]]
    if augmented:
        group = dataset.aug_data[identity["video_id"]]
        payload = next(value for value in group.values()
                       if isinstance(value, dict) and value.get("original") == texts[0])
        texts.extend(payload["augment"][:k])
    length = dataset.max_words
    ids = torch.zeros((len(texts), length), dtype=torch.long)
    mask = torch.zeros_like(ids)
    for index, text in enumerate(texts):
        words = [dataset.SPECIAL_TOKEN["CLS_TOKEN"]] + dataset.tokenizer.tokenize(text)
        words = words[:length - 1] + [dataset.SPECIAL_TOKEN["SEP_TOKEN"]]
        token_ids = dataset.tokenizer.convert_tokens_to_ids(words)
        ids[index, :len(token_ids)] = torch.as_tensor(token_ids, dtype=torch.long)
        mask[index, :len(token_ids)] = 1
    return ids, mask, torch.zeros_like(ids)


def normalization_stats(raw_views, augmented, strategy):
    """Match main.get_score's global (not per-query) normalization."""
    if augmented and strategy in (1, 3):
        return None
    pairs = [aggregate_views(tv, tn, augmented, strategy) for tv, tn in raw_views]
    tv = np.stack([pair[0] for pair in pairs])
    tn = np.stack([pair[1] for pair in pairs])
    stats = (float(tv.mean()), float(tv.std()), float(tn.mean()), float(tn.std()))
    if not np.isfinite(stats).all() or stats[1] == 0 or stats[3] == 0:
        raise ValueError("Cannot calibrate z-score: zero variance or non-finite similarities.")
    return stats


def fuse_and_rank(tv, tn, augmented, strategy, stats):
    tv_score, tn_score = aggregate_views(tv, tn, augmented, strategy)
    if stats is not None:
        tv_mean, tv_std, tn_mean, tn_std = stats
        tv_score = (tv_score - tv_mean) / tv_std
        tn_score = (tn_score - tn_mean) / tn_std
    scores = tv_score + tn_score
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite retrieval scores.")
    # Explicit stable tie policy: gallery order. One rank per original query.
    return scores, np.argsort(-scores, kind="stable")


def metrics_from_ranks(ranks):
    ranks = np.asarray(ranks)
    return {
        "R1": float((ranks <= 1).mean() * 100),
        "R5": float((ranks <= 5).mean() * 100),
        "R10": float((ranks <= 10).mean() * 100),
        "MdR": float(np.median(ranks)), "MnR": float(ranks.mean()),
    }


def video_to_text_metrics(score_rows, identities, indices, gallery_ids):
    """Reverse fused scores, matching normal eval's caption-group max pooling.

    A latency query subset is not a complete text retrieval candidate set:
    do not label its reverse metrics as full-gallery Video-to-Text results.
    For one-caption MSRVTT, this is simply ranking the transposed score matrix.
    """
    if len(indices) != len(identities) or set(indices) != set(range(len(identities))):
        return None
    scores = np.stack(score_rows)
    groups = {video_id: [] for video_id in gallery_ids}
    for position, index in enumerate(indices):
        groups[identities[index]["video_id"]].append(position)
    # Same multi-caption reduction as metrics.tensor_video_to_text_sim:
    # each text candidate group gets the maximum score over its captions.
    grouped = np.stack([scores[groups[vid]].max(axis=0) for vid in gallery_ids])
    order = np.argsort(-grouped.T, axis=1, kind="stable")
    ranks = [int(np.flatnonzero(order[index] == index)[0]) + 1
             for index in range(len(gallery_ids))]
    return metrics_from_ranks(ranks)


def format_retrieval_metrics(metrics, prefix=""):
    return (
        f">>>  {prefix}R@1: {metrics['R1']:.1f} - {prefix}R@5: {metrics['R5']:.1f} "
        f"- {prefix}R@10: {metrics['R10']:.1f} - {prefix}Median R: {metrics['MdR']:.1f} "
        f"- {prefix}Mean R: {metrics['MnR']:.1f}"
    )


@torch.no_grad()
def eval_with_timing(args, model, dataloader, device):
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() != 1:
        raise ValueError("Latency mode requires one process/GPU (--nproc_per_node=1).")
    if not isinstance(dataloader.sampler, torch.utils.data.SequentialSampler):
        raise ValueError("Latency evaluation requires shuffle=False and a sequential sampler.")
    paths = {
        Path(value).resolve() for name in (
            "load_path", "init_model", "val_csv", "train_csv", "data_path",
            "narration_path", "aug_json_path", "timing_queries_csv",
        ) if (value := getattr(args, name, None))
    }
    outputs = {Path(args.timing_log).resolve(),
               Path(str(args.timing_log) + ".results.json").resolve()}
    if outputs & paths:
        raise ValueError("Timing outputs must not overwrite model/data inputs.")
    model = model.module if hasattr(model, "module") else model
    model = model.to(device)
    model.eval()
    identities = query_identities(dataloader.dataset)
    if not identities:
        raise ValueError("No evaluation queries.")
    augmented = args.aug_json_path is not None
    variants = args.fqs_k + 1 if augmented else 1
    if variants < 1:
        raise ValueError("Invalid query budget.")
    gallery_ids = list(dict.fromkeys(item["video_id"] for item in identities))
    gallery_columns = {vid: index for index, vid in enumerate(gallery_ids)}
    indices = select_query_indices(identities, args)
    if augmented:
        validate_augmentations(dataloader.dataset, identities, indices, args.fqs_k)
    wanted = set(indices)
    logger.info("***** Running %s evaluation with per-query timing *****",
                "Enriched" if augmented else "Baseline")
    logger.info("Gallery videos: %d; measured original queries: %d; variants per query: %d",
                len(gallery_ids), len(indices), variants)
    logger.info("[start] extract gallery features (excluded from latency)")
    query_tokens, gallery_batches, seen = {}, [], set()
    row_offset = 0
    # Untimed setup: dataloader I/O and gallery encoders. Actual project loaders
    # are re-tokenized inside each query timer below, not divided from a batch.
    for batch_index, batch in enumerate(dataloader):
        ids, mask, segments, video, video_mask, narration, word_mask, nar_mask = batch
        new_rows = []
        for local in range(ids.shape[0]):
            index = row_offset + local
            if index in wanted:
                text = tuple(t[local].reshape(-1, t.shape[-1]).contiguous().cpu()
                             for t in (ids, mask, segments))
                if text[0].shape[0] != variants:
                    raise ValueError("Augmented tensor budget differs from --fqs_k; check input JSON.")
                query_tokens[index] = text
            vid = identities[index]["video_id"]
            if vid not in seen:
                seen.add(vid)
                new_rows.append(local)
        if new_rows:
            # Every modality/mask is indexed consistently, including word masks.
            v = video[new_rows].to(device)
            vm = video_mask[new_rows].to(device)
            n = narration[new_rows].to(device)
            nw = word_mask[new_rows].to(device)
            nm = nar_mask[new_rows].to(device)
            visual = model.get_visual_output(v, vm)
            nar = model.get_narration_output(n, nw, nm)
            gallery_batches.append((visual, nar, vm, nm))
        row_offset += ids.shape[0]
        if (batch_index + 1) % 10 == 0 or row_offset == len(identities):
            logger.info("Extracting features: %d/%d batches", batch_index + 1, len(dataloader))
    if row_offset != len(identities) or set(query_tokens) != wanted:
        raise ValueError("Latency evaluation requires a complete, ordered evaluation dataloader.")
    logger.info("[finish] extract gallery features")

    online_tokenization = all(hasattr(dataloader.dataset, field) for field in
                              ("tokenizer", "SPECIAL_TOKEN", "max_words"))

    def retrieve(index):
        text = (tokenize_query(dataloader.dataset, identities[index], augmented, args.fqs_k)
                if online_tokenization else query_tokens[index])
        ids, mask, segments = (t.to(device) for t in text)
        sequence, words = model.get_sequence_words_output(ids, segments, mask)
        tv_parts, tn_parts = [], []
        for visual, nar, vm, nm in gallery_batches:
            tv_coarse, tn_coarse, tv_fine, tn_fine = model.get_similarity_logits(
                sequence, words, visual, nar, mask, vm, nm,
            )
            tv_parts.append(((tv_coarse + tv_fine) / 2).float().cpu().numpy())
            tn_parts.append(((tn_coarse + tn_fine) / 2).float().cpu().numpy())
        return np.concatenate(tv_parts, axis=1), np.concatenate(tn_parts, axis=1)

    warmup = getattr(args, "timing_warmup", 3)
    logger.info("Warmup: %d passes (excluded from latency)", warmup)
    for _ in range(warmup):
        tv, tn = retrieve(indices[0])
        a, b = aggregate_views(tv, tn, augmented, args.aggregation_strategy)
        np.argsort(-(a + b), kind="stable")

    raw_views, encoding_matching = [], []
    progress_interval = max(1, getattr(args, "n_display", 100))
    logger.info("[start] measure query encoding and retrieval")
    for position, index in enumerate(indices, 1):
        with measure(device) as watch:
            raw_views.append(retrieve(index))
        encoding_matching.append(watch.seconds)
        if position % progress_interval == 0 or position == len(indices):
            logger.info("Retrieval: %d/%d original queries", position, len(indices))
    logger.info("[finish] query encoding and retrieval")

    # Existing evaluation uses a global z-score. Keep that mathematical
    # protocol, do NOT silently substitute row-wise normalization.
    stats = normalization_stats(raw_views, augmented, args.aggregation_strategy)
    report = TimingReport(
        "Retrieval & Fusion",
        "Một original query và toàn bộ selected variants: tokenization (nếu dataset có tokenizer) "
        "+ token H2D + text encoding "
        "+ similarity trên gallery cache + CPU score transfer + fusion + ranking. "
        "Tổng hai khoảng đo encode/matching và fusion/ranking; GPU synchronized. "
        "Không gồm model/gallery encoding, dataloader I/O, warmup, "
        "global z-score calibration, metrics và ghi file.",
    )
    report.notes += [
        f"Device: {device}; GPU: " + (
            torch.cuda.get_device_name(device) if str(device).startswith("cuda") else "CPU"
        ),
        f"Gallery videos: {len(gallery_ids)}; original queries measured: {len(indices)}; "
        f"variants per query: {variants}; strategy: {args.aggregation_strategy}",
        f"Gallery batch size: {dataloader.batch_size}; query batch size: 1 original; "
        f"warmup passes excluded: {warmup}",
        "Normalization statistics calibrated over the measured query set; "
        "tie policy: stable gallery order.",
        f"Online tokenization included: {online_tokenization}",
        f"Fixed timing query CSV: {getattr(args, 'timing_queries_csv', None)}",
    ]
    results, predictions, ranks = [], {}, []
    fused_score_rows = []
    logger.info("[start] fusion and ranking")
    for position, (index, (tv, tn)) in enumerate(zip(indices, raw_views)):
        identity = identities[index]
        with measure() as watch:
            scores, order = fuse_and_rank(tv, tn, augmented, args.aggregation_strategy, stats)
        fused_score_rows.append(scores)
        rank = int(np.flatnonzero(order == gallery_columns[identity["video_id"]])[0]) + 1
        seconds = encoding_matching[position] + watch.seconds
        report.add(query_label(identity["video_id"], identity["cap_id"]), seconds)
        top = [gallery_ids[int(column)] for column in order[:5]]
        results.append({
            **identity, "gt_rank": rank, "top5": top, "retrieval_fusion_ms": seconds * 1000,
            "encoding_matching_ms": encoding_matching[position] * 1000,
            "fusion_ranking_ms": watch.seconds * 1000,
        })
        ranks.append(rank)
        predictions.setdefault(identity["video_id"], {})[identity["cap_id"]] = {
            "original": identity["original"],
            "aggregator_answer" if augmented else "original_answer": top,
            "gt_rank": rank,
        }
        if (position + 1) % progress_interval == 0 or position + 1 == len(indices):
            logger.info("Fusion/ranking: %d/%d original queries", position + 1, len(indices))
    logger.info("[start] compute_metrics (excluded from latency)")
    metrics = metrics_from_ranks(ranks)
    v2t_metrics = video_to_text_metrics(fused_score_rows, identities, indices, gallery_ids)
    logger.info("[finish] compute_metrics")
    report.notes.append("Text-to-video metrics: " + json.dumps(metrics))
    metric_line = format_retrieval_metrics(metrics)
    logger.info("Text-to-Video:")
    logger.info(metric_line)
    report.notes.append("Text-to-Video: " + metric_line)
    if v2t_metrics is not None:
        v2t_line = format_retrieval_metrics(v2t_metrics, prefix="V2T$")
        logger.info("Video-to-Text:")
        logger.info(v2t_line)
        report.notes.append("Video-to-text metrics: " + json.dumps(v2t_metrics))
        report.notes.append("Video-to-Text: " + v2t_line)
        v2t_scope = (
            "Full query set; reversed fused scores; max pooling over captions "
            "within each video text group; stable gallery-order ties. "
            "V2T metrics are outside the T2V query latency measurement."
        )
    else:
        v2t_scope = (
            "Not computed: only a subset of text queries was measured. "
            "Run timing on all queries for this gallery CSV to report full Video-to-Text metrics."
        )
        logger.info("Video-to-Text: %s", v2t_scope)
    report.notes.append("Video-to-Text scope: " + v2t_scope)
    report.save(args.timing_log)
    result_path = Path(str(args.timing_log) + ".results.json")
    result_path.write_text(json.dumps({
        "metrics": metrics, "gallery_ids": gallery_ids, "queries": results,
        "metrics_v2t": v2t_metrics, "video_to_text_scope": v2t_scope,
        "normalization_stats": stats, "scope": report.scope,
        "timing_queries_csv": getattr(args, "timing_queries_csv", None),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.save_jsons:
        path = Path(args.save_jsons_path)
        if not path.is_absolute():
            path = Path(args.output_dir) / path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(predictions, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Detailed per-query latency TXT: %s", args.timing_log)
    logger.info("Retrieval metrics/results JSON: %s", result_path)
    return args.timing_log

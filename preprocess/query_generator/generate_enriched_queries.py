"""
Standalone script for generating enriched queries using GPT-5-mini
Run this script BEFORE evaluation to prepare enriched data

Usage for MSRVTT:
    python generate_enriched_queries.py \
        --datatype msrvtt \
        --data_path data/MSRVTT/MSRVTT_JSFUSION_test.csv \
        --output_csv data/MSRVTT/MSRVTT_JSFUSION_test_enriched.csv \
        --output_reference data/MSRVTT/MSRVTT_eval_enriched_reference_data.json \
        --output_json data/MSRVTT/MSRVTT_query_augmentation.json \
        --api_key "your-openai-api-key" \
        --n_variations 10

Usage for MSVD:
    python generate_enriched_queries.py \
        --datatype msvd \
        --data_path data/MSVD/test_list.txt \
        --raw_captions data/MSVD/raw-captions.pkl \
        --output_pkl data/MSVD/eval_enriched-caption-complete.pkl \
        --output_reference data/MSVD/enriched_eval_captions.json \
        --output_json data/MSVD/MSVD_standard.json \
        --api_key "your-openai-api-key" \
        --n_variations 10

Usage for DiDeMo:
    python generate_enriched_queries.py \
        --datatype didemo \
        --data_path data/DiDeMo/test_captions.json \
        --output_json data/DiDeMo/DiDeMo_standard.json \
        --api_key "your-openai-api-key" \
        --n_variations 10
"""

import os
import pickle
import argparse
import json
import math
import re
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
import pandas as pd
try:
    from .query_generator_kg import (
        add_generation_arguments, build_prompt, generation_options, write_json,
        generate_enriched_queries as generate_kg_enriched_queries,
    )
    from .timing_utils import TimingReport, measure, query_label, run_quiet_cli
    from .api_cost import request_cost, resolve_pricing, unknown_cost, zero_cost
except ImportError:
    from query_generator_kg import (
        add_generation_arguments, build_prompt, generation_options, write_json,
        generate_enriched_queries as generate_kg_enriched_queries,
    )
    from timing_utils import TimingReport, measure, query_label, run_quiet_cli
    from api_cost import request_cost, resolve_pricing, unknown_cost, zero_cost


def load_original_generator():
    # Lazy import keeps --help and previews usable without the OpenAI package.
    name = f"{__package__}.query_generator" if __package__ else "query_generator"
    return import_module(name)


def run_generation(args, input_captions, query_metadata):
    """Only an explicit triplets file opts into the separate KG generator."""
    if (args.n_variations < 1 or args.max_output_tokens < 1
            or not math.isfinite(args.sleep_time) or args.sleep_time < 0):
        raise ValueError("Invalid generation budget or sleep_time.")
    if args.temperature is not None and not 0 <= args.temperature <= 2:
        raise ValueError("temperature must be in [0, 2].")
    if args.top_p is not None and not 0 < args.top_p <= 1:
        raise ValueError("top_p must be in (0, 1].")
    if args.triplets_json:
        return generate_kg_enriched_queries(
            input_captions=input_captions, output_json_path=args.output_reference,
            datatype=args.datatype, query_metadata=query_metadata,
            **generation_options(args),
        )
    if args.kg_free_json:
        raise ValueError("--kg_free_json requires --triplets_json.")
    if args.dry_run:
        preview = {
            "mode": "kg_free_original",
            "generation_settings": {
                "model": args.model, "n_variations": args.n_variations,
                "temperature": args.temperature, "top_p": args.top_p,
                "max_output_tokens": args.max_output_tokens,
            },
            "queries": {
                key: {
                    **query_metadata[key], "original": caption,
                    "prompt": build_prompt(caption, args.n_variations, args.datatype),
                } for key, caption in input_captions.items()
            },
        }
        path = str(args.metadata_json or args.output_reference + ".metadata.json") + ".preview.json"
        write_json(path, preview)
        print(f"Original KG-free prompt preview: {path}; no API calls.")
        return {}
    metadata_path = args.metadata_json or args.output_reference + ".metadata.json"
    if os.path.exists(metadata_path):
        raise ValueError(
            "This reference has metadata from the newer generator. Use a separate "
            "reference path for the original KG-free generator."
        )
    # Apply CLI decoding settings and time calls externally, preserving the
    # original generator's source and prompt.
    pricing = resolve_pricing(
        args.model, getattr(args, "input_price_per_million", None),
        getattr(args, "cached_input_price_per_million", None),
        getattr(args, "output_price_per_million", None),
    )
    original = load_original_generator()
    report = TimingReport(
        "LLM KG-free (original generator)",
        "Một API request trả về toàn bộ N aug queries; gồm network/SDK retries; "
        "không gồm parse, sleep, client loading hay ghi file.",
        pricing=pricing,
    )
    report.notes.append(
        f"Model={args.model}; N={args.n_variations}; temperature={args.temperature}; "
        f"top_p={args.top_p}; max_output_tokens={args.max_output_tokens}; "
        "prompt=original query_generator.py."
    )
    existing = {}
    if os.path.exists(args.output_reference):
        with open(args.output_reference, encoding="utf-8") as stream:
            existing = json.load(stream)
    pending = []
    for key in input_captions:
        identity = query_metadata[key]
        label = query_label(identity["video_id"], identity["cap_id"])
        if key in existing:
            report.add(
                label, status="cached_not_measured",
                cost=zero_cost(max(0, len(existing[key]) - 1), "cached_no_new_charge"),
            )
        else:
            pending.append((key, label))
    queue = iter(pending)
    factory = original.OpenAI
    measured_keys = []

    def timed_factory(*factory_args, **factory_kwargs):
        sdk = factory(*factory_args, **factory_kwargs)

        def create(*call_args, **call_kwargs):
            key, label = next(queue)
            call_kwargs["max_output_tokens"] = args.max_output_tokens
            for name in ("temperature", "top_p"):
                value = getattr(args, name)
                if value is None:
                    call_kwargs.pop(name, None)
                else:
                    call_kwargs[name] = value
            try:
                with measure() as watch:
                    response = sdk.responses.create(*call_args, **call_kwargs)
            except Exception:
                report.add(label, watch.seconds, status="error", cost=unknown_cost())
                raise
            row = report.add(
                label, watch.seconds, status="error",
                cost=request_cost(response, call_kwargs.get("input", ""), [], pricing),
            )
            measured_keys.append((key, row))
            # Mirror the original parser before it pads short outputs with the
            # original caption. Padding is not a newly generated augmentation.
            variants = []
            seen = {" ".join(input_captions[key].lower().split())}
            for line in response.output_text.strip().splitlines():
                line = line.strip()
                normalized = " ".join(line.lower().split())
                if normalized and normalized not in seen:
                    seen.add(normalized)
                    variants.append(line)
            variants = variants[:args.n_variations]
            cost = request_cost(response, call_kwargs.get("input", ""), variants, pricing)
            row.update(status="ok", cost=cost)
            return response

        return SimpleNamespace(responses=SimpleNamespace(create=create))

    original.OpenAI = timed_factory
    try:
        result = original.generate_enriched_queries(
            input_captions=input_captions, output_json_path=args.output_reference,
            api_key=args.api_key or os.environ.get("OPENAI_API_KEY"),
            n_variations=args.n_variations, model=args.model, sleep_time=args.sleep_time,
        )
        for key, row in measured_keys:
            values = result.get(key, [])
            normalized = {" ".join(value.lower().split()) for value in values}
            if (row["status"] == "ok" and (
                    len(values) != args.n_variations + 1 or len(normalized) != len(values)
                    or row["cost"]["n_generated"] != args.n_variations)):
                row["status"] = "invalid_generation_excluded"
        return result
    finally:
        original.OpenAI = factory
        report.save(args.timing_log)

def load_msrvtt_csv(csv_path):
    print(f"Loading MSRVTT CSV from: {csv_path}")
    df = pd.read_csv(csv_path)
    if df['key'].duplicated().any():
        raise ValueError("MSRVTT CSV contains duplicate query keys.")
    
    data = {}
    for _, row in df.iterrows():
        key = row['key']
        data[key] = {
            'vid_key': row['vid_key'],
            'video_id': row['video_id'],
            'sentence': row['sentence']
        }
    
    print(f"Loaded {len(data)} MSRVTT queries")
    return data

def load_msvd_data(test_list_path, raw_captions_path):
    print(f"Loading MSVD test list from: {test_list_path}")
    with open(test_list_path, 'r') as f:
        test_videos = [line.strip() for line in f if line.strip()]
    
    print(f"Loading MSVD captions from: {raw_captions_path}")
    with open(raw_captions_path, 'rb') as f:
        all_captions = pickle.load(f)
    
    test_data = {}
    for video_id in test_videos:
        if video_id in all_captions:
            original_captions = all_captions[video_id]
            first = original_captions[0]
            first_caption_text = first if isinstance(first, str) else ' '.join(first)
            test_data[video_id] = {
                'original_captions': original_captions,
                'first_caption_text': first_caption_text
            }
    
    print(f"Loaded {len(test_data)} MSVD test videos")
    return test_data


def load_didemo_queries(json_path):
    """Accept video -> text or video -> cap_i -> text/{original: text}."""
    with open(json_path, encoding="utf-8-sig") as stream:
        data = json.load(stream)
    if not isinstance(data, dict):
        raise ValueError("DiDeMo input must be a video dictionary.")
    captions, metadata = {}, {}
    for video_id, payload in data.items():
        groups = {"cap_1": payload} if isinstance(payload, str) else payload
        if not isinstance(groups, dict) or not groups:
            raise ValueError(f"Invalid DiDeMo captions for {video_id}.")
        for cap_id, value in groups.items():
            if not re.fullmatch(r"cap_[1-9]\d*", cap_id):
                raise ValueError(f"Invalid caption ID: {video_id}/{cap_id}")
            text = value.get("original") if isinstance(value, dict) else value
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Missing original query: {video_id}/{cap_id}")
            key = video_id if len(groups) == 1 and cap_id == "cap_1" else f"{video_id}::{cap_id}"
            if key in captions:
                raise ValueError(f"Duplicate DiDeMo query ID: {key}")
            captions[key] = text
            metadata[key] = {"video_id": video_id, "cap_id": cap_id}
    return captions, metadata

def save_msrvtt_enriched_csv(enriched_data, original_data, output_csv_path, n_variations=10):
    print(f"Saving enriched MSRVTT CSV to: {output_csv_path}")
    rows = []
    for key in sorted(original_data.keys()):
        vid_key = original_data[key]['vid_key']
        video_id = original_data[key]['video_id']
        
        if key in enriched_data:
            captions = enriched_data[key]
        else:
            captions = [original_data[key]['sentence']] * (n_variations + 1)
        
        rows.append({
            'key': key,
            'vid_key': vid_key,
            'video_id': video_id,
            'sentence': captions[0]
        })
        
        for j in range(1, n_variations + 1):
            enriched_key = f"{key}_{j}"
            rows.append({
                'key': enriched_key,
                'vid_key': vid_key,
                'video_id': video_id,
                'sentence': captions[j] if j < len(captions) else captions[0]
            })
    
    df = pd.DataFrame(rows)
    df.to_csv(output_csv_path, index=False)
    print(f"Saved {len(rows)} rows to {output_csv_path}")

def save_msvd_enriched_pkl(enriched_data, original_captions_dict, output_pkl_path,
                           n_variations=10, query_metadata=None):
    print(f"Saving enriched MSVD pickle to: {output_pkl_path}")
    output_data = {}
    metadata = {}
    
    by_video = {}
    for key, captions in enriched_data.items():
        identity = (query_metadata or {}).get(key, {"video_id": key, "cap_id": "cap_1"})
        by_video.setdefault(identity["video_id"], {})[identity["cap_id"]] = captions

    for video_id, generated_groups in by_video.items():
        all_captions_tokenized = []
        video_metadata = []
        
        if video_id in original_captions_dict:
            original_caps = original_captions_dict[video_id]
            num_originals = len(original_caps)
            
            for idx, original_cap_tokens in enumerate(original_caps):
                if isinstance(original_cap_tokens, str):
                    original_cap_tokens = original_cap_tokens.split()
                all_captions_tokenized.append(original_cap_tokens)
                group_start = len(all_captions_tokenized) - 1
                generated = generated_groups.get(f"cap_{idx + 1}")
                if generated is not None:
                    for enriched_text in generated[1:1 + n_variations]:
                        tokens = enriched_text.lower().split()
                        all_captions_tokenized.append(tokens)
                else:
                    # Preserve the legacy first-caption-only protocol, explicitly
                    # marking untouched captions in metadata instead of calling GPT.
                    for _ in range(n_variations):
                        all_captions_tokenized.append(original_cap_tokens)
                
                group_end = len(all_captions_tokenized)
                video_metadata.append({
                    'original_index': idx,
                    'group_range': (group_start, group_end),
                    'original_text': ' '.join(original_cap_tokens),
                    'enriched_count': n_variations,
                    'generated': generated is not None,
                })
        else:
            print(f"Warning: {video_id} not in original_captions_dict")
            continue
        
        output_data[video_id] = all_captions_tokenized
        metadata[video_id] = {
            'num_original_captions': num_originals,
            'total_captions': len(all_captions_tokenized),
            'groups': video_metadata
        }
    
    with open(output_pkl_path, 'wb') as f:
        pickle.dump(output_data, f)
    
    total_captions = sum(len(caps) for caps in output_data.values())
    print(f"Saved {len(output_data)} videos with {total_captions} total captions to {output_pkl_path}")
    return metadata

def save_reference_json(enriched_data, output_json_path):
    print(f"Saving reference JSON to: {output_json_path}")
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(enriched_data, f, indent=2, ensure_ascii=False)
    print(f"Saved reference data to {output_json_path}")

# --- THÊM HÀM LƯU CHUẨN HOÁ MỚI CHO OUTPUT JSON ---
def save_standard_json(enriched_data, datatype, original_data, output_json_path,
                       query_metadata=None):
    """
    Format output for all datasets:
    {
      "video_id_1": {
        "cap_1": {
          "original": "origin_cap_1",
          "augment": ["aug_1", "aug_2", ..., "aug_n"]
        }
      }
    }

    Caption IDs are numbered cap_1, cap_2, ... within each video in input
    order. Original captions and augmentation order are preserved.
    """
    print(f"Saving standardized JSON to: {output_json_path}")
    unified_data = {}
    
    for key, captions in enriched_data.items():
        if not captions:
            continue
            
        original_cap = captions[0]
        aug_caps = captions[1:]
        
        if query_metadata is not None:
            video_id = query_metadata[key]["video_id"]
        elif datatype == "msrvtt" and original_data is not None:
            # Đối với MSRVTT, key là 'ret0', 'ret1'..., cần lấy lại video_id
            video_id = original_data[key]['video_id']
        else:
            # Đối với MSVD và DiDeMo, key chính là video_id, 
            # mỗi video đang được lấy caption đầu tiên
            video_id = key
            
        if video_id not in unified_data:
            unified_data[video_id] = {}

        # Dùng cùng định dạng cap_1, cap_2, ... cho mọi dataset.
        # Không ghi đè nếu nhiều queries MSRVTT cùng thuộc một video.
        cap_id = (query_metadata[key]["cap_id"] if query_metadata is not None else
                  f"cap_{len(unified_data[video_id]) + 1}")
        if cap_id in unified_data[video_id]:
            raise ValueError(f"Duplicate query identity: {video_id}/{cap_id}")
            
        unified_data[video_id][cap_id] = {
            "original": original_cap,
            "augment": aug_caps
        }
        
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(unified_data, f, indent=2, ensure_ascii=False)
        
    print(f"Saved {len(unified_data)} videos in standardized format to {output_json_path}")
# --------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate enriched queries using GPT",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    # Bổ sung lựa chọn didemo
    parser.add_argument("--datatype", type=str, required=True,
                       choices=["msrvtt", "msvd", "didemo"],
                       help="Dataset type: msrvtt, msvd or didemo")
    
    parser.add_argument("--data_path", type=str, required=True,
                       help="Path to input data file (CSV, test_list.txt, or JSON for didemo)")
    parser.add_argument("--raw_captions", type=str, default=None,
                       help="Path to raw-captions.pkl (MSVD only)")
    
    parser.add_argument("--output_csv", type=str, default=None,
                       help="Optional output CSV path (MSRVTT only)")
    parser.add_argument("--output_pkl", type=str, default=None,
                       help="Optional output pickle path (MSVD only)")
    parser.add_argument("--output_reference", type=str, default=None,
                       help="Raw resumable reference cache; use separate files per configuration.")
    
    # --- THÊM THAM SỐ OUTPUT CHUẨN HOÁ CHO CẢ 3 DATASET ---
    parser.add_argument("--output_json", type=str, default=None,
                       help="Output JSON path: video_id -> cap_1, cap_2, ... -> original/augment (all datasets)")
    # ------------------------------------------------------

    add_generation_arguments(parser, default_model="gpt-5-mini")
    parser.add_argument("--max_samples", type=int, default=None, help="Max number of samples to process (for testing)")
    parser.add_argument("--msvd_all_captions", action="store_true",
                        help="Generate for every MSVD caption, not only cap_1 (many more API calls).")
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.datatype == "msvd":
        if args.raw_captions is None:
            parser.error("--raw_captions is required for MSVD")
    elif args.msvd_all_captions:
        parser.error("--msvd_all_captions is only valid for MSVD.")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max_samples must be positive.")
    if not any((args.output_json, args.output_reference, args.output_csv, args.output_pkl)):
        parser.error("Specify --output_json or another output path.")
    
    print("="*70)
    print("ENRICHED QUERY GENERATION")
    print("="*70)
    print(f"Dataset: {args.datatype.upper()}")
    print(f"Model: {args.model}")
    print(f"Variations per caption: {args.n_variations}")
    print("="*70)
    
    input_captions = {}
    query_metadata = {}
    original_data = None
    original_captions_dict = {}

    if args.datatype == "msrvtt":
        print("\n[MSRVTT] Loading data...")
        original_data = load_msrvtt_csv(args.data_path)
        caption_counts = {}
        for key, data in original_data.items():
            input_captions[key] = data['sentence']
            video_id = data['video_id']
            caption_counts[video_id] = caption_counts.get(video_id, 0) + 1
            query_metadata[key] = {
                "video_id": video_id, "cap_id": f"cap_{caption_counts[video_id]}",
            }
        print(f"Extracted {len(input_captions)} captions to enrich")
        
    elif args.datatype == "msvd":
        print("\n[MSVD] Loading data...")
        test_data = load_msvd_data(args.data_path, args.raw_captions)
        for video_id, video_data in test_data.items():
            original_captions_dict[video_id] = video_data['original_captions']
            captions = video_data['original_captions']
            for index, caption in enumerate(captions if args.msvd_all_captions else captions[:1], 1):
                key = f"{video_id}::cap_{index}" if args.msvd_all_captions else video_id
                input_captions[key] = caption if isinstance(caption, str) else ' '.join(caption)
                query_metadata[key] = {"video_id": video_id, "cap_id": f"cap_{index}"}
        print(f"Extracted {len(input_captions)} MSVD queries")
        
    # --- LOGIC ĐỌC DỮ LIỆU ĐẦU VÀO CỦA DIDEMO ---
    elif args.datatype == "didemo":
        print("\n[DiDeMo] Loading data...")
        input_captions, query_metadata = load_didemo_queries(args.data_path)
        print(f"Loaded {len(input_captions)} queries from DiDeMo JSON")
    # --------------------------------------------
    
    if args.max_samples:
        print(f"\nLimiting to first {args.max_samples} samples for testing")
        input_captions = dict(list(input_captions.items())[:args.max_samples])
    
    print(f"\nTotal captions to enrich: {len(input_captions)}")
    
    # Tạo đường dẫn lưu Reference mặc định nếu người dùng không truyền vào nhưng logic cần
    if not args.output_reference:
        output_dir = os.path.dirname(args.output_json) if args.output_json else os.path.dirname(args.data_path)
        mode = "kg_guided" if args.triplets_json else "kg_free"
        args.output_reference = (
            args.output_json + ".reference.json" if args.output_json else
            os.path.join(output_dir, f"{args.datatype}_{mode}_reference_data.json")
        )
    if args.timing_log is None:
        args.timing_log = (args.output_json or args.output_reference) + ".llm_timing.txt"
    output_paths = [p for p in (
        args.output_reference, args.output_json, args.output_csv, args.output_pkl,
        args.metadata_json or args.output_reference + ".metadata.json",
        args.timing_log, args.timing_log + ".kg.txt",
    ) if p]
    resolved_outputs = [Path(p).resolve() for p in output_paths]
    if len(set(resolved_outputs)) != len(resolved_outputs):
        parser.error("Reference, metadata and final output paths must be different.")
    input_paths = [p for p in (
        args.data_path, args.raw_captions, args.triplets_json, args.kg_free_json,
    ) if p]
    if set(resolved_outputs) & {Path(p).resolve() for p in input_paths}:
        parser.error("Output paths must not overwrite input files.")
    if not args.dry_run:
        for path in output_paths:
            Path(path).parent.mkdir(parents=True, exist_ok=True)

    print("\n" + "="*70)
    print("GENERATING ENRICHED QUERIES...")
    print("="*70)
    
    enriched_data = run_generation(args, input_captions, query_metadata)
    if args.dry_run:
        return
    
    print("\nQuery generation completed!")
    print(f"Generated {len(enriched_data)} enriched video captions")
    
    print("\n" + "="*70)
    print("SAVING OUTPUT FILES...")
    print("="*70)
    
    # 1. Lưu các Output Đặc trưng Dataset / Reference 
    if args.datatype == "msrvtt":
        if args.output_csv:
            selected_originals = {key: original_data[key] for key in enriched_data}
            save_msrvtt_enriched_csv(enriched_data, selected_originals, args.output_csv, args.n_variations)
        # Do not re-key the reference cache to video IDs: resume needs ret IDs.
        
    elif args.datatype == "msvd":
        if args.output_pkl:
            save_msvd_enriched_pkl(
                enriched_data, original_captions_dict, args.output_pkl,
                args.n_variations, query_metadata,
            )

    # 2. LƯU ĐỊNH DẠNG JSON CHUẨN HOÁ CHO TẤT CẢ DATASETS
    if args.output_json:
        save_standard_json(
            enriched_data, args.datatype, original_data, args.output_json, query_metadata,
        )

    print("\n" + "="*70)
    print("COMPLETED!")
    print("="*70)
    return args.timing_log

if __name__ == "__main__":
    run_quiet_cli(main, live_output=True)

"""Deterministic, conservative selection of entity-matched KG triplets.

This is a lexical safeguard, NOT an entailment or semantic fidelity model.
No retrieval results, ground-truth video captions, or model downloads are used.
"""

import json
import re
from pathlib import Path


STOP_WORDS = set(
    "a an the is are was were be been being am to of in on at for from with "
    "and or as by into onto about something someone it its their his her "
    "this that these those".split()
)
NEGATIONS = {"not", "no", "never", "without", "neither", "nor", "cannot"}
IRREGULAR = {
    "men": "man", "women": "woman", "children": "child",
    "people": "person", "ran": "run", "running": "run",
    "sang": "sing", "sung": "sing", "drove": "drive", "driven": "drive",
    "rode": "ride", "ridden": "ride", "held": "hold", "holding": "hold",
    "threw": "throw", "thrown": "throw", "caught": "catch",
    "went": "go", "gone": "go", "made": "make", "took": "take",
    "taken": "take", "gave": "give", "given": "give", "saw": "see",
}


def tokens(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower().replace("’", "'"))


def word_forms(word):
    """Small inflection matcher; deliberately not a synonym dictionary."""
    word = IRREGULAR.get(word, word)
    forms = {word}
    if len(word) > 4 and word.endswith("ies"):
        forms.add(word[:-3] + "y")
    if len(word) > 4 and word.endswith("ing"):
        base = word[:-3]
        forms.update((base, base + "e"))
        if len(base) > 2 and base[-1] == base[-2]:
            forms.add(base[:-1])
    if len(word) > 3 and word.endswith("ed"):
        base = word[:-2]
        forms.update((base, word[:-1]))
        if len(base) > 2 and base[-1] == base[-2]:
            forms.add(base[:-1])
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us")):
        forms.add(word[:-1])
        if word.endswith(("ches", "shes", "xes", "zes", "ses", "oes")):
            forms.add(word[:-2])
    return forms


def content_tokens(text):
    return [word for word in tokens(text) if word not in STOP_WORDS]


def overlap(words, query_forms):
    if not words:
        return 0.0
    return sum(bool(word_forms(word) & query_forms) for word in words) / len(words)


def load_triplets(path):
    with open(path, encoding="utf-8-sig") as stream:
        data = json.load(stream)
    if not isinstance(data, dict):
        raise ValueError("Triplets JSON must be video_id -> cap_id -> list of triplets.")
    for video_id, captions in data.items():
        if not isinstance(captions, dict):
            raise ValueError(f"Triplets for {video_id} must be a caption dictionary.")
        for cap_id, triplets in captions.items():
            if not isinstance(triplets, list):
                raise ValueError(f"Triplets for {video_id}/{cap_id} must be a list.")
    return data


def get_triplets(data, video_id, cap_id):
    """Missing IDs are errors, distinct from an explicitly empty triplet list."""
    candidates = [video_id]
    if Path(video_id).suffix.lower() in (".mp4", ".webm", ".avi", ".mov"):
        candidates.append(str(Path(video_id).with_suffix("")))
    else:
        candidates.extend(video_id + suffix for suffix in (".mp4", ".webm"))
    matches = [key for key in candidates if key in data]
    if video_id in matches:
        key = video_id
    elif len(matches) == 1:
        key = matches[0]
    else:
        raise ValueError(f"Missing or ambiguous triplet video ID: {video_id}")
    if cap_id not in data[key]:
        raise ValueError(f"Missing triplet caption: {key}/{cap_id}. Check caption order.")
    return data[key][cap_id]


def select_triplets(query, triplets, max_triplets=5, min_entity_overlap=0.5,
                    max_context_chars=1200):
    """Require relation-token support and entity overlap before ranking.

    Greedy coverage favours distinct relations/entities across long queries.
    The context character budget includes the serialized JSON brackets.
    """
    if max_triplets < 1 or max_context_chars < 2:
        raise ValueError("KG max_triplets must be >= 1 and context budget >= 2.")
    if not 0 < min_entity_overlap <= 1:
        raise ValueError("KG entity overlap must be in (0, 1].")
    query_words = tokens(query)
    query_forms = set().union(*(word_forms(w) for w in query_words)) if query_words else set()
    rejected = {}

    def reject(reason):
        rejected[reason] = rejected.get(reason, 0) + 1

    if set(query_words) & NEGATIONS or any(w.endswith("n't") for w in query_words):
        return [], {
            "raw_count": len(triplets), "eligible_count": 0, "selected_count": 0,
            "reason": "negated_query", "rejected": {"negated_query": len(triplets)},
            "selected_scores": [], "context_chars": 2,
        }

    seen, candidates = set(), []
    for index, item in enumerate(triplets):
        if not isinstance(item, dict) or not all(
                isinstance(item.get(k), str) and item[k].strip()
                for k in ("head", "rel", "tail")):
            reject("invalid")
            continue
        triplet = {k: " ".join(item[k].split()) for k in ("head", "rel", "tail")}
        identity = tuple(triplet[k].lower() for k in ("head", "rel", "tail"))
        if identity in seen:
            reject("duplicate")
            continue
        seen.add(identity)
        relation = content_tokens(triplet["rel"])
        if set(tokens(" ".join(triplet.values()))) & NEGATIONS:
            reject("negated_triplet")
            continue
        if not relation or overlap(relation, query_forms) < 1.0:
            reject("unsupported_relation")
            continue
        head_score = overlap(content_tokens(triplet["head"]), query_forms)
        tail_score = overlap(content_tokens(triplet["tail"]), query_forms)
        if min(head_score, tail_score) < min_entity_overlap:
            reject("entity_overlap")
            continue
        score = 0.6 + 0.4 * (head_score + tail_score) / 2
        concepts = set()
        for word in content_tokens(" ".join(triplet.values())):
            concepts.update(word_forms(word) & query_forms)
        candidates.append({
            "triplet": triplet, "score": score, "concepts": concepts, "index": index,
        })

    eligible_count = len(candidates)
    selected, scores, covered = [], [], set()
    while candidates and len(selected) < max_triplets:
        candidates.sort(key=lambda c: (
            -(c["score"] + 0.15 * len(c["concepts"] - covered) /
              max(1, len(c["concepts"]))), c["index"],
        ))
        candidate = candidates.pop(0)
        proposed = selected + [candidate["triplet"]]
        if len(json.dumps(proposed, ensure_ascii=False)) > max_context_chars:
            reject("context_budget")
            continue
        selected = proposed
        scores.append(round(candidate["score"], 4))
        covered.update(candidate["concepts"])
    reason = "selected" if selected else (
        "empty" if not triplets else "no_eligible_context"
    )
    return selected, {
        "raw_count": len(triplets), "eligible_count": eligible_count,
        "selected_count": len(selected), "reason": reason,
        "rejected": rejected, "selected_scores": scores,
        "context_chars": len(json.dumps(selected, ensure_ascii=False)),
    }

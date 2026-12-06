"""Text-generation cost estimates from API usage and explicit USD token rates.

These are estimates, not invoices. Per-augmentation figures allocate one shared
request's prompt/output cost; the API does not bill each paraphrase separately.
"""

import math
from functools import lru_cache
from numbers import Real


PRICING_URL = "https://developers.openai.com/api/docs/pricing"
PRICING_CHECKED = "2026-12-06"
API_COST_LABEL = "API cost/query (USD/query gốc, ước tính)"
# Standard text prices, USD per million tokens: input, cached input, output.
STANDARD_PRICES = {
    "gpt-4.1-mini": (0.40, 0.10, 1.60),
    "gpt-4.1": (2.00, 0.50, 8.00),
    "gpt-4o-mini": (0.15, 0.075, 0.60),
    "gpt-4o": (2.50, 1.25, 10.00),
    "gpt-5-mini": (0.25, 0.025, 2.00),
}
PRICE_ALIASES = {
    "gpt-4.1-mini-2025-04-14": "gpt-4.1-mini",
    "gpt-4.1-2025-04-14": "gpt-4.1",
    "gpt-4o-mini-2024-07-18": "gpt-4o-mini",
    "gpt-4o-2024-08-06": "gpt-4o",
    "gpt-4o-2024-11-20": "gpt-4o",
}


def resolve_pricing(model, input_price_per_million=None,
                    cached_input_price_per_million=None, output_price_per_million=None):
    custom = any(value is not None for value in (
        input_price_per_million, cached_input_price_per_million, output_price_per_million,
    ))
    if custom:
        if input_price_per_million is None or output_price_per_million is None:
            raise ValueError("Custom prices require both --input_price_per_million and --output_price_per_million.")
        rates = (
            input_price_per_million,
            input_price_per_million if cached_input_price_per_million is None else cached_input_price_per_million,
            output_price_per_million,
        )
        source = "custom (cached input defaults to input rate if not supplied)"
    else:
        base = model if model in STANDARD_PRICES else PRICE_ALIASES.get(model)
        if base is None:
            raise ValueError(
                f"No verified price preset for {model}. Supply explicit input/output "
                "USD-per-million prices before making paid calls."
            )
        rates, source = STANDARD_PRICES[base], PRICING_URL
    if not all(isinstance(rate, Real) and math.isfinite(rate) and rate >= 0 for rate in rates):
        raise ValueError("Token prices must be finite, nonnegative USD-per-million values.")
    return {
        "model": model, "currency": "USD", "input_per_million": float(rates[0]),
        "cached_input_per_million": float(rates[1]), "output_per_million": float(rates[2]),
        "source": source, "checked_at": PRICING_CHECKED if not custom else None,
        "tier": "custom" if custom else "standard",
    }


def field(obj, name, default=None):
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def token_count(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    if not math.isfinite(value) or value < 0 or int(value) != value:
        return None
    return int(value)


@lru_cache(maxsize=16)
def token_encoder(model):
    try:
        import tiktoken
        try:
            return tiktoken.encoding_for_model(model)
        except KeyError:
            return tiktoken.get_encoding("o200k_base")
    except Exception:
        # No installation/network access is required for primary API-usage costs.
        return None


def estimate_tokens(text, model):
    encoder = token_encoder(model)
    if encoder is not None:
        try:
            return len(encoder.encode(text, disallowed_special=())), "estimated_tiktoken"
        except Exception:
            pass
    # Explicit rough fallback for these English queries, never called actual usage.
    return math.ceil(len(text.encode("utf-8")) / 4), "estimated_utf8_bytes_div4"


def zero_cost(n, reason):
    return {
        "is_api_request": False, "total_usd": 0.0, "n_generated": n,
        "per_aug_usd": [0.0] * n, "mean_per_aug_usd": 0.0 if n else None,
        "usage_source": reason, "tokens": None, "allocation": "no_new_api_request",
    }


def unknown_cost(n=0, reason="request_failed_no_usage"):
    return {
        "is_api_request": True, "total_usd": None, "n_generated": n,
        "per_aug_usd": [None] * n, "mean_per_aug_usd": None,
        "usage_source": reason, "tokens": None, "allocation": "unknown",
    }


def request_cost(response, prompt, variants, pricing):
    """Allocate shared input equally and output proportionally by token length.

    Total cost uses reported aggregate tokens whenever possible. Weights per
    variant are estimates even when aggregate API usage is exact, because
    formatting, discarded text and hidden output overhead are shared.
    """
    usage = field(response, "usage")
    input_tokens = token_count(field(usage, "input_tokens", field(usage, "prompt_tokens")))
    output_tokens = token_count(field(usage, "output_tokens", field(usage, "completion_tokens")))
    details = field(usage, "input_tokens_details", field(usage, "prompt_tokens_details"))
    cached_tokens = token_count(field(details, "cached_tokens", 0))
    source = "api_usage"
    if input_tokens is None or output_tokens is None or cached_tokens is None or cached_tokens > input_tokens:
        input_tokens, source = estimate_tokens(prompt, pricing["model"])
        output_tokens, output_source = estimate_tokens(field(response, "output_text", "") or "", pricing["model"])
        if output_source != source:
            source = "estimated_mixed_tokenizers"
        cached_tokens = 0
    n = len(variants)
    tier = field(response, "service_tier")
    if tier not in (None, "default", "standard", "auto") and pricing["tier"] != "custom":
        result = unknown_cost(n, f"nonstandard_service_tier:{tier}; supply custom prices")
        result.update(tokens={"input": input_tokens, "cached_input": cached_tokens, "output": output_tokens},
                      pricing=pricing, service_tier=tier)
        return result
    input_usd = (
        (input_tokens - cached_tokens) * pricing["input_per_million"]
        + cached_tokens * pricing["cached_input_per_million"]
    ) / 1_000_000
    output_usd = output_tokens * pricing["output_per_million"] / 1_000_000
    total = input_usd + output_usd
    weights = [estimate_tokens(text, pricing["model"])[0] for text in variants]
    allocations = []
    if n:
        denominator = sum(weights)
        allocations = [
            input_usd / n + output_usd * (weight / denominator if denominator else 1 / n)
            for weight in weights
        ]
        # Keep the unrounded list sum equal to this request's aggregate estimate.
        allocations[-1] = total - sum(allocations[:-1])
    return {
        "is_api_request": True, "total_usd": total, "input_usd": input_usd,
        "output_usd": output_usd, "n_generated": n,
        "per_aug_usd": allocations, "mean_per_aug_usd": total / n if n else None,
        "tokens": {"input": input_tokens, "cached_input": cached_tokens, "output": output_tokens},
        "usage_source": source, "variant_token_weights_estimated": weights,
        "allocation": "estimated_equal_input_plus_output_token_proportions",
        "pricing": pricing, "service_tier": tier or "default",
    }


def money(value):
    return "N/A" if value is None else f"${value:.10f}"


def cost_row_text(row, duration):
    cost = row.get("cost") or unknown_cost(reason="missing_cost_record")
    numbers = ", ".join("null" if amount is None else f"{amount:.12f}"
                        for amount in cost["per_aug_usd"])
    tokens = cost.get("tokens")
    token_info = (
        f"; tokens(input/cached/output)={tokens['input']}/{tokens['cached_input']}/{tokens['output']}"
        if tokens else ""
    )
    return (
        f"{row['label']}: Thời gian chạy: {duration} - "
        f"Tổng tiền (USD, ước tính): {money(cost['total_usd'])} ([{numbers}]) - "
        f"Số tiền trung bình/aug query (phân bổ): {money(cost['mean_per_aug_usd'])} "
        f"[{row['status']}; N={cost['n_generated']}; {cost['usage_source']}{token_info}]"
    )


def cost_summary_lines(rows, pricing):
    requests = [(row, row.get("cost") or unknown_cost())
                for row in rows if (row.get("cost") or {}).get("is_api_request", False)]
    known = [cost for _, cost in requests if cost["total_usd"] is not None]
    unknown = len(requests) - len(known)
    successful = [cost for row, cost in requests if row["status"] == "ok"]
    complete = successful and all(cost["total_usd"] is not None for cost in successful)
    successful_total = sum(cost["total_usd"] for cost in successful) if complete else None
    api_mean = successful_total / len(successful) if complete else None
    aug_count = sum(cost["n_generated"] for cost in successful)
    aug_mean = successful_total / aug_count if complete and aug_count else None
    total = sum(cost["total_usd"] for cost in known)
    incomplete = f" (chưa gồm {unknown} requests không xác định được tiền)" if unknown else ""
    if unknown and not known:
        total_text = "N/A" + incomplete
    else:
        total_text = money(total) + incomplete
    return [
        "", "CHI PHÍ API — ƯỚC TÍNH USD, KHÔNG PHẢI HÓA ĐƠN",
        f"Model: {pricing['model']}; input/cached input/output USD per 1M tokens: "
        f"{pricing['input_per_million']}/{pricing['cached_input_per_million']}/{pricing['output_per_million']}",
        f"Nguồn giá: {pricing['source']}; ngày đối chiếu: {pricing['checked_at']}",
        "Công thức: ((input-cached)*giá_input + cached*giá_cached + output*giá_output)/1e6.",
        "List theo aug là PHÂN BỔ ƯỚC TÍNH: chia đều input, chia output theo độ dài token từng câu.",
        "API chỉ trả usage tổng của request; list không phải tiền tính riêng từng câu.",
        "Báo cáo chi phí lượt chạy hiện tại, không cộng chi phí cache/reuse từ những lần chạy trước.",
        "N và list chỉ đếm các aug hợp lệ được giữ lại; không tính original hoặc câu padding.",
        "Không gồm thuế/credit, phí dịch vụ khác hoặc retry không trả được usage.",
        "Nếu thiếu usage: ước tính bằng tiktoken hoặc ceil(UTF-8 bytes/4); "
        "không biết cached tokens và không đo chính xác framing/hidden tokens.",
        f"Số requests có usage API: {sum(c['usage_source'] == 'api_usage' for _, c in requests)}",
        f"Số requests phải ước tính tokens: {sum(c['usage_source'].startswith('estimated_') for _, c in requests)}",
        f"Tổng tiền sử dụng (USD, ước tính từ responses): {total_text}",
        "Tổng tiền gồm cả responses sinh thiếu/lỗi nếu nhận được usage; trung bình bên dưới chỉ tính sinh đủ thành công.",
        f"{API_COST_LABEL}: {money(api_mean)}",
        f"Số query gốc mới sinh thành công dùng tính API cost/query: {len(successful)}",
        f"Số tiền trung bình/aug query sinh thành công (USD, phân bổ): {money(aug_mean)}",
        "API cost/query = chi phí các requests sinh thành công / số original queries tương ứng.",
        "Cache/reuse không phát sinh phí mới và không kéo thấp trung bình của generation.",
    ]

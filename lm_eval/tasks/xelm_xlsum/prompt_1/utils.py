import unicodedata

from transformers import AutoTokenizer


TOKENIZER_NAME = "google/gemma-3-4b-pt"
MAX_PROMPT_TOKENS = 1920
PROMPT_TOKEN_BUFFER = 80


PROMPT_RESTART_MARKERS = (
    "\nDocument in",
    "\nSummary:",
    "\nProvide a summary",
    "\n\nDocument in",
    "\n\nSummary:",
    "\n\nProvide a summary",
)

SPECIAL_TOKEN_MARKERS = (
    "</s>",
    "<eos>",
    "<bos>",
    "<pad>",
)


def process_docs(dataset):
    """Keep XLSUM examples that fit Gemma's 2048-token eval context.

    lm-eval reserves 128 tokens for generation, leaving 1920 prompt tokens.
    We filter on article text length with a prompt buffer so the full rendered
    prompt does not get left-truncated before generation.
    """
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    max_text_tokens = MAX_PROMPT_TOKENS - PROMPT_TOKEN_BUFFER

    def fits_context(batch):
        encoded = tokenizer(batch["text"], add_special_tokens=False, truncation=False)
        return [len(ids) <= max_text_tokens for ids in encoded["input_ids"]]

    before = len(dataset)
    filtered = dataset.filter(
        fits_context,
        batched=True,
        desc=f"Filtering XLSUM to <= {max_text_tokens} article tokens",
    )
    after = len(filtered)
    dropped = before - after

    lang = getattr(dataset.info, "config_name", "unknown")
    split = "unknown"
    if before:
        gem_id = dataset[0].get("gem_id", "")
        parts = gem_id.rsplit("-", 2)
        if len(parts) >= 2:
            split = parts[-2]

    pct = 100.0 * dropped / before if before else 0.0
    print(
        f"[xelm_xlsum_filter] language={lang} split={split} "
        f"kept={after} dropped={dropped} total={before} dropped_pct={pct:.2f}% "
        f"max_article_tokens={max_text_tokens}"
    )

    return filtered


def clean_generation(text):
    """Remove common base-LM continuation artifacts before ROUGE scoring."""
    if text is None:
        return ""

    text = text.lstrip()

    for marker in SPECIAL_TOKEN_MARKERS:
        text = text.replace(marker, "")

    cut_points = []
    for marker in PROMPT_RESTART_MARKERS:
        idx = text.find(marker)
        if idx >= 0:
            cut_points.append(idx)
    if cut_points:
        text = text[: min(cut_points)]

    return " ".join(text.split())


def rougeL(items):
    """Pass through predictions and references for aggregate scoring."""
    ref, pred = items
    return ref, clean_generation(pred)


def _strip_token_punctuation(token):
    start = 0
    end = len(token)

    while start < end and unicodedata.category(token[start])[0] in {"P", "S"}:
        start += 1
    while end > start and unicodedata.category(token[end - 1])[0] in {"P", "S"}:
        end -= 1

    return token[start:end]


def _tokenize_for_rouge(text):
    """Unicode-safe whitespace tokenizer for multilingual ROUGE-L.

    The default evaluate.load("rouge") path can return zero overlap for Bengali
    text even when predictions and references share visible words. XLSUM uses
    languages with whitespace-delimited words, so this keeps words intact while
    stripping surrounding punctuation and symbols.
    """
    tokens = []
    for token in text.lower().split():
        token = _strip_token_punctuation(token)
        if token:
            tokens.append(token)
    return tokens


def _lcs_length(xs, ys):
    if not xs or not ys:
        return 0

    prev = [0] * (len(ys) + 1)
    for x in xs:
        curr = [0]
        for j, y in enumerate(ys, start=1):
            if x == y:
                curr.append(prev[j - 1] + 1)
            else:
                curr.append(max(prev[j], curr[-1]))
        prev = curr
    return prev[-1]


def _rouge_l_score(pred, ref):
    pred_tokens = _tokenize_for_rouge(pred)
    ref_tokens = _tokenize_for_rouge(ref)
    if not pred_tokens or not ref_tokens:
        return 0.0

    lcs = _lcs_length(pred_tokens, ref_tokens)
    precision = lcs / len(pred_tokens)
    recall = lcs / len(ref_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def rougeL_agg(items):
    refs = list(zip(*items))[0]
    preds = list(zip(*items))[1]
    scores = [_rouge_l_score(pred, ref) for pred, ref in zip(preds, refs)]
    return sum(scores) / len(scores) if scores else 0.0

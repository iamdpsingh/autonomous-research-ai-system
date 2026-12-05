"""Hybrid evidence retrieval, multi-format parsing, claim extraction, and citation analysis."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .security import ResearchError, sanitize_source_text

SUPPORTED_SOURCE_EXTENSIONS = frozenset({".json", ".jsonl", ".csv", ".md", ".txt"})

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n+")

_POSITIVE_RE = re.compile(
    r"\b(?:increas(?:e[sd]?|ing)|improv(?:e[sd]?|ing|ement)|outperform(?:s|ed|ing)?|"
    r"higher|gain[sd]?|positive|exceed(?:s|ed|ing)?|boost(?:s|ed|ing)?|"
    r"elevat(?:e[sd]?|ing)|statistically\s+significant|reject(?:s|ed)?\s+(?:the\s+)?null|"
    r"support(?:s|ed|ing)?|confirm(?:s|ed|ing)?|beat(?:s|ing)?|faster|reduc(?:e[sd]?|ing)\s+latency)\b",
    re.IGNORECASE,
)

_NEGATIVE_RE = re.compile(
    r"\b(?:decreas(?:e[sd]?|ing)|declin(?:e[sd]?|ing)|underperform(?:s|ed|ing)?|"
    r"lower|loss(?:es)?|negative|revers(?:e[sd]?|al|ing)|fail(?:s|ed|ing)?(?:\s+to)?|"
    r"no\s+(?:significant\s+)?(?:effect|difference|evidence|improvement|gain)|"
    r"not\s+(?:statistically\s+)?significant|cannot\s+reject|falsif(?:y|ies|ied)|"
    r"drawdown|degrad(?:e[sd]?|ation|ing)|contradict(?:s|ed|ing)?|worse|slower)\b",
    re.IGNORECASE,
)

_NEGATED_POSITIVE_RE = re.compile(
    r"\b(?:no|not|never|did\s+not|does\s+not|cannot|failed\s+to|without)\s+"
    r"(?:statistically\s+)?(?:significant(?:ly)?\s+)?"
    r"(?:increas(?:e[sd]?|ing)|improv(?:e[sd]?|ing|ement)|outperform(?:s|ed|ing)?|"
    r"higher|gain[sd]?|positive|exceed(?:s|ed)?|boost(?:s|ed)?|support(?:s|ed)?)\b",
    re.IGNORECASE,
)

_P_VALUE_RE = re.compile(
    r"\bp(?:[\s_-]*value)?\s*[=<>:]\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)",
    re.IGNORECASE,
)
_METRIC_KV_RE = re.compile(
    r"\b(sharpe(?:\s+ratio)?|sortino|calmar|effect(?:\s+size)?|eta[_\s-]?squared|"
    r"r2|r\^2|auc|accuracy|f1|p95|p99|p50|latency|mean|return|alpha|beta|z[_\s-]?score)"
    r"\s*(?:of|was|is|=|:)?\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)\b",
    re.IGNORECASE,
)
_PERCENT_RE = re.compile(r"([-+]?[0-9]+(?:\.[0-9]+)?)\s*%")
_NUMBER_RE = re.compile(r"([-+]?[0-9]+(?:\.[0-9]+)?)")
_REF_LINE_RE = re.compile(r"^(?:references?|citations?|cites)\s*:\s*(.+)$", re.IGNORECASE)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _normalize_references(raw_refs: Any) -> list[str]:
    """Normalize reference entries into a deduplicated list of non-empty strings."""
    if not raw_refs:
        return []
    items = [raw_refs] if isinstance(raw_refs, str) else list(raw_refs)
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        if isinstance(item, dict):
            val = str(
                item.get("source_id")
                or item.get("id")
                or item.get("title")
                or item.get("ref")
                or ""
            ).strip()
        else:
            val = str(item).strip()
        if val and val not in seen:
            seen.add(val)
            out.append(val)
    return out


def _extract_references_from_obj(obj: dict[str, Any]) -> list[str]:
    raw_refs = obj.get("references")
    if raw_refs is None:
        raw_refs = obj.get("citations")
    if raw_refs is None:
        raw_refs = obj.get("cites")
    return _normalize_references(raw_refs)


def _extract_text_references(text: str) -> list[str]:
    refs: list[str] = []
    for line in text.splitlines():
        m = _REF_LINE_RE.match(line.strip())
        if m:
            parts = [p.strip(" []()") for p in m.group(1).split(",")]
            refs.extend(p for p in parts if p)
    return _normalize_references(refs)


def _parse_csv_source(raw: str, filename: str) -> tuple[str, dict[str, Any]]:
    reader = csv.DictReader(io.StringIO(raw))
    if not reader.fieldnames:
        raise ResearchError(f"CSV source {filename!r} is missing header columns")
    fieldnames = [f.strip() for f in reader.fieldnames if f is not None and f.strip()]
    if not fieldnames:
        raise ResearchError(f"CSV source {filename!r} has empty header columns")

    col_raw: dict[str, list[str]] = {col: [] for col in fieldnames}
    row_count = 0
    for row in reader:
        row_count += 1
        for col in fieldnames:
            val = row.get(col)
            if val is not None and str(val).strip() != "":
                col_raw[col].append(str(val).strip())

    numeric_columns: dict[str, list[float]] = {}
    for col, values in col_raw.items():
        if not values:
            continue
        parsed_vals: list[float] = []
        is_numeric = True
        for v in values:
            try:
                num = float(v)
            except ValueError:
                is_numeric = False
                break
            if not math.isfinite(num):
                is_numeric = False
                break
            parsed_vals.append(num)
        if is_numeric and parsed_vals:
            numeric_columns[col] = parsed_vals

    dataset: dict[str, Any] = {}
    for col, vals in numeric_columns.items():
        dataset[col] = vals
    if numeric_columns:
        dataset["columns"] = numeric_columns
        if len(numeric_columns) == 1 and "values" not in dataset:
            dataset["values"] = next(iter(numeric_columns.values()))

    summary_parts = [
        f"CSV dataset {filename} ({row_count} rows, columns: {', '.join(fieldnames)})."
    ]
    for col, vals in numeric_columns.items():
        arr = np.asarray(vals, dtype=float)
        summary_parts.append(
            f"Column {col}: n={len(vals)}, mean={float(np.mean(arr)):.6f}, "
            f"std={float(np.std(arr, ddof=1)) if len(vals) > 1 else 0.0:.6f}, "
            f"min={float(np.min(arr)):.6f}, max={float(np.max(arr)):.6f}."
        )
    for col in fieldnames:
        if col not in numeric_columns and col_raw[col]:
            sample_vals = ", ".join(col_raw[col][:5])
            summary_parts.append(f"Text column {col}: {sample_vals}.")

    return "\n".join(summary_parts), dataset


def _merge_datasets(records: list[dict[str, Any]]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for rec in records:
        ds = rec.get("dataset")
        if not isinstance(ds, dict):
            continue
        for k, v in ds.items():
            if isinstance(v, list) and k in merged and isinstance(merged[k], list):
                merged[k].extend(v)
            elif k not in merged:
                merged[k] = list(v) if isinstance(v, list) else v
    return merged


def _resolve_stance(stances: list[str]) -> str:
    cleaned = [s.strip().lower() for s in stances if s and s.strip()]
    if "contradicting" in cleaned:
        return "contradicting"
    if "supporting" in cleaned:
        return "supporting"
    return cleaned[0] if cleaned else "neutral"


def parse_workspace_source(path: Path | str) -> dict[str, Any]:
    """Parse a workspace source file (.json, .jsonl, .csv, .md, .txt) with provenance."""
    src_path = Path(path)
    if not src_path.exists() or not src_path.is_file():
        raise ResearchError(f"Workspace source file not found: {src_path}")

    suffix = src_path.suffix.lower()
    if suffix not in SUPPORTED_SOURCE_EXTENSIONS:
        raise ResearchError(
            f"Unsupported workspace source format {suffix!r}; "
            f"supported: {sorted(SUPPORTED_SOURCE_EXTENSIONS)}"
        )

    raw = src_path.read_text(encoding="utf-8")
    sha256 = hashlib.sha256(raw.encode("utf-8")).hexdigest()

    source_id = src_path.stem
    title = src_path.name
    stance = "neutral"
    dataset: dict[str, Any] = {}
    references: list[str] = []
    content = raw

    if suffix == ".json":
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ResearchError(f"Malformed JSON in {src_path.name}: {exc}") from exc

        if isinstance(obj, dict):
            source_id = str(obj.get("source_id") or src_path.stem)
            title = str(obj.get("title") or src_path.name)
            content = str(obj.get("content") or obj.get("summary") or obj.get("text") or raw)
            stance = str(obj.get("stance") or "neutral").strip().lower()
            raw_ds = obj.get("dataset")
            dataset = raw_ds if isinstance(raw_ds, dict) else {}
            references = _extract_references_from_obj(obj)
        elif isinstance(obj, list):
            dict_items = [r for r in obj if isinstance(r, dict)]
            content = "\n".join(
                str(r.get("content") or r.get("summary") or r.get("text") or json.dumps(r))
                for r in dict_items
            )
            stance = _resolve_stance([str(r.get("stance", "")) for r in dict_items])
            dataset = _merge_datasets(dict_items)
            all_refs: list[str] = []
            for r in dict_items:
                all_refs.extend(_extract_references_from_obj(r))
            references = _normalize_references(all_refs)
        else:
            content = str(obj)

    elif suffix == ".jsonl":
        records: list[dict[str, Any]] = []
        for idx, line in enumerate(raw.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ResearchError(
                    f"Malformed JSONL line {idx} in {src_path.name}: {exc}"
                ) from exc
            if isinstance(rec, dict):
                records.append(rec)
        if not records:
            raise ResearchError(f"JSONL source {src_path.name} contains no object records")

        content_lines: list[str] = []
        stances: list[str] = []
        all_refs = []
        for rec in records:
            text_part = rec.get("content") or rec.get("summary") or rec.get("text")
            content_lines.append(str(text_part) if text_part is not None else json.dumps(rec))
            if "stance" in rec:
                stances.append(str(rec["stance"]))
            all_refs.extend(_extract_references_from_obj(rec))
        content = "\n".join(content_lines)
        stance = _resolve_stance(stances)
        dataset = _merge_datasets(records)
        references = _normalize_references(all_refs)
        if len(records) == 1 and records[0].get("source_id"):
            source_id = str(records[0]["source_id"])
        if len(records) == 1 and records[0].get("title"):
            title = str(records[0]["title"])

    elif suffix == ".csv":
        content, dataset = _parse_csv_source(raw, src_path.name)
        stance = "neutral"

    else:  # .md or .txt
        content = raw
        stance = "neutral"
        references = _extract_text_references(raw)

    clean_text, flags = sanitize_source_text(content)
    return {
        "source_id": source_id,
        "title": title,
        "format": suffix,
        "origin": f"workspace:{src_path.name}",
        "sha256": sha256,
        "stance": stance,
        "content": clean_text,
        "dataset": dataset,
        "references": references,
        "injection_flags": flags,
        "injection_blocked": bool(flags),
        "metadata": {"flags": flags, "format": suffix, "path": str(src_path)},
    }


def _split_long_segment(segment: str, max_chars: int) -> list[str]:
    """Split an oversized segment on word boundaries (or hard character slices if needed)."""
    words = segment.split()
    if not words:
        return [segment[i : i + max_chars] for i in range(0, len(segment), max_chars)]
    pieces: list[str] = []
    current = ""
    for word in words:
        if len(word) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            for i in range(0, len(word), max_chars):
                pieces.append(word[i : i + max_chars])
            continue
        candidate = word if not current else f"{current} {word}"
        if len(candidate) <= max_chars:
            current = candidate
        else:
            pieces.append(current)
            current = word
    if current:
        pieces.append(current)
    return pieces


def chunk_source_text(source_id: str, text: str, max_chars: int = 400) -> list[dict[str, Any]]:
    """Split text on paragraph/sentence boundaries into deterministic provenance-hashed chunks."""
    if max_chars <= 0:
        raise ResearchError("max_chars must be a positive integer")
    stripped = text.strip()
    if not stripped:
        return []

    units: list[str] = []
    for para in _PARAGRAPH_SPLIT_RE.split(stripped):
        para = para.strip()
        if not para:
            continue
        for sent in _SENTENCE_SPLIT_RE.split(para):
            sent = sent.strip()
            if not sent:
                continue
            if len(sent) <= max_chars:
                units.append(sent)
            else:
                units.extend(_split_long_segment(sent, max_chars))

    raw_chunks: list[str] = []
    current = ""
    for unit in units:
        candidate = unit if not current else f"{current} {unit}"
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                raw_chunks.append(current)
            current = unit
    if current:
        raw_chunks.append(current)

    chunks: list[dict[str, Any]] = []
    for idx, chunk_text in enumerate(raw_chunks):
        digest = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()
        chunks.append(
            {
                "chunk_id": f"{source_id}#chunk_{idx}",
                "source_id": source_id,
                "chunk_index": idx,
                "text": chunk_text,
                "sha256": digest,
                "token_count": len(_tokenize(chunk_text)),
            }
        )
    return chunks


class HybridRetriever:
    """Hybrid BM25 + TF-IDF Cosine Similarity retriever over provenance-tracked chunks."""

    def __init__(
        self,
        chunks: list[dict[str, Any]] | None = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if k1 < 0 or not (0.0 <= b <= 1.0):
            raise ResearchError("BM25 parameters require k1 >= 0 and 0 <= b <= 1")
        self.k1 = float(k1)
        self.b = float(b)
        self._chunks: list[dict[str, Any]] = []
        self._doc_tokens: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._avgdl: float = 0.0
        self._idf: dict[str, float] = {}
        self._vectorizer: TfidfVectorizer | None = None
        self._tfidf_matrix: Any = None
        if chunks is not None:
            self.index_chunks(chunks)

    def index_chunks(self, chunks: list[dict[str, Any]]) -> None:
        """Build both BM25 inverted statistics and TF-IDF matrix over chunk texts."""
        self._chunks = [dict(c) for c in chunks]
        n_docs = len(self._chunks)
        if n_docs == 0:
            self._doc_tokens = []
            self._doc_lens = []
            self._avgdl = 0.0
            self._idf = {}
            self._vectorizer = None
            self._tfidf_matrix = None
            return

        tokenized_docs = [_tokenize(str(c.get("text", ""))) for c in self._chunks]
        self._doc_tokens = [Counter(toks) for toks in tokenized_docs]
        self._doc_lens = [len(toks) for toks in tokenized_docs]
        self._avgdl = (sum(self._doc_lens) / n_docs) if n_docs else 0.0

        df: Counter[str] = Counter()
        for counts in self._doc_tokens:
            for term in counts:
                df[term] += 1

        self._idf = {
            term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0) for term, freq in df.items()
        }

        texts = [str(c.get("text", "")) for c in self._chunks]
        vectorizer = TfidfVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b")
        try:
            self._tfidf_matrix = vectorizer.fit_transform(texts)
            self._vectorizer = vectorizer
        except ValueError:
            # Empty vocabulary (e.g., punctuation-only chunks)
            self._vectorizer = None
            self._tfidf_matrix = None

    def _bm25_scores(self, query_tokens: list[str]) -> np.ndarray:
        n_docs = len(self._chunks)
        scores = np.zeros(n_docs, dtype=float)
        if not query_tokens or self._avgdl <= 0.0:
            return scores
        for idx, counts in enumerate(self._doc_tokens):
            dl = self._doc_lens[idx]
            norm = 1.0 - self.b + self.b * (dl / self._avgdl)
            total = 0.0
            for term in query_tokens:
                tf = counts.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                total += idf * (tf * (self.k1 + 1.0)) / (tf + self.k1 * norm)
            scores[idx] = total
        return scores

    def search(self, query: str, top_k: int = 5, bm25_weight: float = 0.5) -> list[dict[str, Any]]:
        """Rank indexed chunks by weighted combination of normalized BM25 and TF-IDF cosine."""
        if top_k < 1:
            raise ResearchError("top_k must be >= 1")
        if not (0.0 <= bm25_weight <= 1.0):
            raise ResearchError("bm25_weight must be between 0.0 and 1.0")
        if not self._chunks:
            return []

        q_tokens = _tokenize(query)
        bm25_raw = self._bm25_scores(q_tokens)
        max_bm25 = float(np.max(bm25_raw)) if len(bm25_raw) else 0.0
        bm25_norm = bm25_raw / max_bm25 if max_bm25 > 0.0 else np.zeros_like(bm25_raw)

        if self._vectorizer is not None and self._tfidf_matrix is not None and query.strip():
            q_vec = self._vectorizer.transform([query])
            tfidf_scores = (self._tfidf_matrix @ q_vec.T).toarray().ravel()
        else:
            tfidf_scores = np.zeros(len(self._chunks), dtype=float)

        combined = bm25_weight * bm25_norm + (1.0 - bm25_weight) * tfidf_scores
        ranked_indices = sorted(
            range(len(self._chunks)),
            key=lambda i: (-float(combined[i]), int(self._chunks[i].get("chunk_index", i))),
        )[:top_k]

        results: list[dict[str, Any]] = []
        for idx in ranked_indices:
            chunk = self._chunks[idx]
            comb_val = round(float(combined[idx]), 6)
            results.append(
                {
                    "source_id": chunk.get("source_id"),
                    "chunk_id": chunk.get("chunk_id"),
                    "chunk_index": chunk.get("chunk_index", idx),
                    "sha256": chunk.get("sha256"),
                    "text": chunk.get("text", ""),
                    "token_count": chunk.get("token_count", 0),
                    "score": comb_val,
                    "combined_score": comb_val,
                    "bm25_score": round(float(bm25_norm[idx]), 6),
                    "bm25_raw_score": round(float(bm25_raw[idx]), 6),
                    "tfidf_score": round(float(tfidf_scores[idx]), 6),
                }
            )
        return results


def _classify_sentence_polarity(sentence: str, declared_stance: str) -> str:
    negated_pos = bool(_NEGATED_POSITIVE_RE.search(sentence))
    has_neg = bool(_NEGATIVE_RE.search(sentence)) or negated_pos
    has_pos = bool(_POSITIVE_RE.search(sentence)) and not negated_pos

    if has_neg and not has_pos:
        return "negative"
    if has_pos and not has_neg:
        return "positive"
    if has_neg and has_pos:
        return "negative" if negated_pos else "neutral"
    stance_norm = declared_stance.strip().lower()
    if stance_norm == "contradicting":
        return "negative"
    if stance_norm == "supporting":
        return "positive"
    return "neutral"


def _extract_numeric_metric(sentence: str) -> tuple[str, float | None]:
    p_match = _P_VALUE_RE.search(sentence)
    if p_match:
        return "p_value", float(p_match.group(1))
    kv_match = _METRIC_KV_RE.search(sentence)
    if kv_match:
        metric = re.sub(r"[\s-]+", "_", kv_match.group(1).strip().lower())
        return metric, float(kv_match.group(2))
    pct_match = _PERCENT_RE.search(sentence)
    if pct_match:
        return "percent_change", float(pct_match.group(1))
    num_match = _NUMBER_RE.search(sentence)
    if num_match:
        return "numeric_metric", float(num_match.group(1))
    return "qualitative_assertion", None


def _extract_dataset_claims(
    source_id: str, dataset: dict[str, Any], start_idx: int
) -> list[dict[str, Any]]:
    claims: list[dict[str, Any]] = []
    idx = start_idx

    def _add(statement: str, polarity: str, val: float, metric: str, conf: float) -> None:
        nonlocal idx
        claims.append(
            {
                "claim_id": f"{source_id}_claim_{idx}",
                "source_id": source_id,
                "statement": statement,
                "polarity": polarity,
                "numeric_value": round(float(val), 6),
                "metric_name": metric,
                "confidence": round(conf, 4),
            }
        )
        idx += 1

    if "treatment" in dataset and "control" in dataset:
        treat = np.asarray(dataset["treatment"], dtype=float)
        ctrl = np.asarray(dataset["control"], dtype=float)
        if len(treat) >= 1 and len(ctrl) >= 1:
            diff = float(np.mean(treat) - np.mean(ctrl))
            pol = "positive" if diff > 0 else ("negative" if diff < 0 else "neutral")
            n_min = min(len(treat), len(ctrl))
            _add(
                f"Dataset treatment mean minus control mean = {diff:.6f} (n={n_min}).",
                pol,
                diff,
                "mean_difference",
                0.85,
            )

    if "returns" in dataset:
        rets = np.asarray(dataset["returns"], dtype=float)
        if len(rets) >= 2:
            mean_r = float(np.mean(rets))
            std_r = float(np.std(rets, ddof=1)) or 1e-9
            sharpe = float(math.sqrt(252.0) * mean_r / std_r)
            pol = "positive" if sharpe > 0 else ("negative" if sharpe < 0 else "neutral")
            _add(
                f"Dataset returns annualized Sharpe = {sharpe:.6f} "
                f"(mean={mean_r:.6f}, n={len(rets)}).",
                pol,
                sharpe,
                "sharpe",
                0.85,
            )

    if "baseline_ms" in dataset and "candidate_ms" in dataset:
        base = np.asarray(dataset["baseline_ms"], dtype=float)
        cand = np.asarray(dataset["candidate_ms"], dtype=float)
        if len(base) >= 1 and len(cand) >= 1:
            reduction = float(np.mean(base) - np.mean(cand))
            pol = "positive" if reduction > 0 else ("negative" if reduction < 0 else "neutral")
            _add(
                f"Dataset latency mean reduction = {reduction:.6f} ms.",
                pol,
                reduction,
                "latency_reduction_ms",
                0.85,
            )

    if "values" in dataset and "treatment" not in dataset and "returns" not in dataset:
        vals = np.asarray(dataset["values"], dtype=float)
        if len(vals) >= 1:
            mean_v = float(np.mean(vals))
            pol = "positive" if mean_v > 0 else ("negative" if mean_v < 0 else "neutral")
            _add(
                f"Dataset values mean = {mean_v:.6f} (n={len(vals)}).",
                pol,
                mean_v,
                "mean_value",
                0.80,
            )

    if "x" in dataset and "y" in dataset:
        x_arr = np.asarray(dataset["x"], dtype=float)
        y_arr = np.asarray(dataset["y"], dtype=float)
        if len(x_arr) >= 2 and len(x_arr) == len(y_arr):
            if np.std(x_arr) > 0 and np.std(y_arr) > 0:
                corr = float(np.corrcoef(x_arr, y_arr)[0, 1])
            else:
                corr = 0.0
            pol = "positive" if corr > 0 else ("negative" if corr < 0 else "neutral")
            _add(
                f"Dataset (x, y) Pearson correlation = {corr:.6f} (n={len(x_arr)}).",
                pol,
                corr,
                "correlation",
                0.80,
            )

    if not claims and isinstance(dataset.get("columns"), dict):
        for col_name, col_vals in dataset["columns"].items():
            arr = np.asarray(col_vals, dtype=float)
            if len(arr) >= 1:
                mean_c = float(np.mean(arr))
                pol = "positive" if mean_c > 0 else ("negative" if mean_c < 0 else "neutral")
                _add(
                    f"Dataset column {col_name} mean = {mean_c:.6f} (n={len(arr)}).",
                    pol,
                    mean_c,
                    f"mean_{col_name}",
                    0.75,
                )
                break

    return claims


def extract_claims(
    source_id: str,
    text: str,
    dataset: dict[str, Any] | None = None,
    declared_stance: str = "neutral",
) -> list[dict[str, Any]]:
    """Extract directional and quantitative claims from source text and optional dataset."""
    claims: list[dict[str, Any]] = []
    idx = 0

    for sent in _SENTENCE_SPLIT_RE.split(text.strip()):
        sentence = sent.strip()
        if not sentence:
            continue
        has_signal = bool(
            _POSITIVE_RE.search(sentence)
            or _NEGATIVE_RE.search(sentence)
            or _P_VALUE_RE.search(sentence)
            or _METRIC_KV_RE.search(sentence)
        )
        if not has_signal:
            continue

        polarity = _classify_sentence_polarity(sentence, declared_stance)
        metric_name, numeric_val = _extract_numeric_metric(sentence)
        confidence = 0.55
        if numeric_val is not None:
            confidence += 0.25
        if polarity != "neutral":
            confidence += 0.1
        if metric_name == "p_value" and numeric_val is not None and numeric_val < 0.05:
            confidence = min(0.98, confidence + 0.05)

        claims.append(
            {
                "claim_id": f"{source_id}_claim_{idx}",
                "source_id": source_id,
                "statement": sentence,
                "polarity": polarity,
                "numeric_value": numeric_val,
                "metric_name": metric_name,
                "confidence": round(min(0.99, confidence), 4),
            }
        )
        idx += 1

    if dataset:
        claims.extend(_extract_dataset_claims(source_id, dataset, idx))

    if not claims and declared_stance.strip().lower() in {"supporting", "contradicting"}:
        pol = "positive" if declared_stance.strip().lower() == "supporting" else "negative"
        claims.append(
            {
                "claim_id": f"{source_id}_claim_0",
                "source_id": source_id,
                "statement": text.strip()[:240] or f"Declared {declared_stance} source.",
                "polarity": pol,
                "numeric_value": None,
                "metric_name": "declared_stance",
                "confidence": 0.5,
            }
        )

    return claims


def detect_contradictions(
    sources: list[dict[str, Any]],
    claims: list[dict[str, Any]],
) -> dict[str, Any]:
    """Detect explicit stance contradictions and implicit claim conflicts across primary sources."""
    primary_sources = [s for s in sources if not bool(s.get("is_self_generated", False))]
    primary_ids = {str(s.get("source_id")) for s in primary_sources if s.get("source_id")}
    source_by_id = {
        str(s["source_id"]): s for s in primary_sources if s.get("source_id") is not None
    }

    claims_by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in claims:
        sid = str(c.get("source_id", ""))
        if not primary_ids or sid in primary_ids:
            claims_by_source[sid].append(c)

    conflicts: list[dict[str, Any]] = []
    explicit_supporting: set[str] = set()
    explicit_contradicting: set[str] = set()
    positive_sources: dict[str, list[dict[str, Any]]] = {}
    negative_sources: dict[str, list[dict[str, Any]]] = {}

    for sid, src in source_by_id.items():
        stance = str(src.get("stance", "neutral")).strip().lower()
        if stance == "supporting":
            explicit_supporting.add(sid)
        elif stance == "contradicting":
            explicit_contradicting.add(sid)
            conflicts.append(
                {
                    "type": "explicit_stance",
                    "source_id": sid,
                    "title": src.get("title", sid),
                    "detail": f"Primary source {sid} carries explicit stance='contradicting'.",
                }
            )

    for sid, src_claims in claims_by_source.items():
        pos = [c for c in src_claims if c.get("polarity") == "positive"]
        neg = [c for c in src_claims if c.get("polarity") == "negative"]
        if pos:
            positive_sources[sid] = pos
        if neg:
            negative_sources[sid] = neg

        src = source_by_id.get(sid, {})
        stance = str(src.get("stance", "neutral")).strip().lower()
        if stance == "supporting" and neg and not pos:
            conflicts.append(
                {
                    "type": "stance_claim_mismatch",
                    "source_id": sid,
                    "detail": (
                        f"Source {sid} is marked supporting but asserts negative claim: "
                        f"{neg[0].get('statement', '')[:120]}"
                    ),
                }
            )

    for pos_sid, pos_claims in positive_sources.items():
        for neg_sid, neg_claims in negative_sources.items():
            if pos_sid == neg_sid:
                continue
            conflicts.append(
                {
                    "type": "implicit_polarity_conflict",
                    "source_a": pos_sid,
                    "source_b": neg_sid,
                    "claim_a": pos_claims[0].get("statement", ""),
                    "claim_b": neg_claims[0].get("statement", ""),
                    "metric_name": pos_claims[0].get("metric_name")
                    or neg_claims[0].get("metric_name"),
                    "detail": (
                        f"Primary source {pos_sid} claims positive effect while "
                        f"{neg_sid} claims negative/reversal effect."
                    ),
                }
            )

    supporting_ids = explicit_supporting | (set(positive_sources) - explicit_contradicting)
    contradicting_ids = set(explicit_contradicting)
    if positive_sources and negative_sources:
        # Negative-claim sources conflict with positive-claim sources unless same source only
        for neg_sid in negative_sources:
            if any(pos_sid != neg_sid for pos_sid in positive_sources):
                contradicting_ids.add(neg_sid)

    return {
        "has_contradiction": len(conflicts) > 0,
        "conflicts": conflicts,
        "supporting_count": len(supporting_ids),
        "contradicting_count": len(contradicting_ids),
    }


def _cycles_from_start(
    start: str,
    adj: dict[str, list[str]],
    seen_canonical: set[tuple[str, ...]],
    found_cycles: list[list[str]],
) -> None:
    path: list[str] = [start]
    blocked: set[str] = set()
    blocked_map: dict[str, set[str]] = defaultdict(set)

    def _unblock(u: str) -> None:
        stack = [u]
        while stack:
            curr = stack.pop()
            if curr in blocked:
                blocked.remove(curr)
                stack.extend(blocked_map.pop(curr, set()))

    def _dfs(curr: str, root: str) -> bool:
        found = False
        blocked.add(curr)
        for nxt in adj.get(curr, []):
            if nxt < root:
                continue
            if nxt == root:
                cycle = [*path, root]
                key = tuple(path)
                if key not in seen_canonical:
                    seen_canonical.add(key)
                    found_cycles.append(cycle)
                found = True
            elif nxt not in blocked:
                path.append(nxt)
                if _dfs(nxt, root):
                    found = True
                path.pop()
        if found:
            _unblock(curr)
        else:
            for nxt in adj.get(curr, []):
                if nxt >= root:
                    blocked_map[nxt].add(curr)
        return found

    _dfs(start, start)


def detect_citation_cycles(edges: list[tuple[str, str]]) -> list[list[str]]:
    """Find all elementary directed cycles in citation edges (from_id, to_id) via DFS."""
    adj: dict[str, list[str]] = defaultdict(list)
    nodes_set: set[str] = set()
    for src, dst in edges:
        s_node, d_node = str(src), str(dst)
        nodes_set.add(s_node)
        nodes_set.add(d_node)
        if d_node not in adj[s_node]:
            adj[s_node].append(d_node)

    for node in adj:
        adj[node].sort()

    found_cycles: list[list[str]] = []
    seen_canonical: set[tuple[str, ...]] = set()
    for start in sorted(nodes_set):
        _cycles_from_start(start, adj, seen_canonical, found_cycles)
    return found_cycles

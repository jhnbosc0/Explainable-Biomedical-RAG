"""
Explainable Biomedical RAG — research prototype.

Workflow:
1) Generate an initial LLM answer and atomic claims BEFORE literature retrieval.
2) Retrieve and rank PMC evidence independently for each claim.
3) Verify each claim against only its own evidence.
4) Validate source IDs and labels deterministically.
5) Revise the answer using verified claim/evidence mappings.
6) Optionally evaluate retrieval and claim verification against manually reviewed CSV annotations.

This is a research prototype, not a clinical decision support system.
"""

from __future__ import annotations

import io
import json
import os
import re
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from typing import Any

import pandas as pd
import streamlit as st
from Bio import Entrez
from openai import OpenAI
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


st.set_page_config(page_title="Explainable Biomedical RAG", page_icon="🧬", layout="wide")

APP_TITLE = "Explainable Biomedical RAG"
DEFAULT_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
VALID_LABELS = {"Supported", "Partially supported", "Unsupported", "Contradicted", "Inconclusive"}
LABEL_ALIASES = {
    "supported": "Supported",
    "fully supported": "Supported",
    "partially supported": "Partially supported",
    "partial": "Partially supported",
    "unsupported": "Unsupported",
    "not supported": "Unsupported",
    "insufficient evidence": "Unsupported",
    "contradicted": "Contradicted",
    "refuted": "Contradicted",
    "inconclusive": "Inconclusive",
    "not assessable": "Inconclusive",
    "not assessed": "Inconclusive",
}
STOPWORDS = {
    "what", "which", "who", "when", "where", "why", "how", "does", "do", "did",
    "is", "are", "was", "were", "can", "could", "would", "should", "the", "a",
    "an", "and", "or", "of", "in", "on", "to", "for", "with", "from", "by", "as",
    "at", "be", "been", "being", "it", "its", "this", "that", "these", "those",
    "describe", "explain", "identify", "tell", "me", "about", "please", "give",
    "list", "name", "effect", "effects", "role", "relationship", "associated",
    "association", "among", "between", "using", "based",
}
SYNONYMS = {
    "tnbc": ["triple-negative breast cancer"],
    "triple-negative breast cancer": ["TNBC"],
    "ici": ["immune checkpoint inhibitor", "immune checkpoint blockade"],
    "icis": ["immune checkpoint inhibitors", "immune checkpoint blockade"],
    "pd-l1": ["CD274", "programmed death-ligand 1"],
    "pd-1": ["PDCD1", "programmed cell death protein 1"],
    "tmb": ["tumor mutational burden"],
    "msi-h": ["microsatellite instability-high"],
    "mrd": ["minimal residual disease"],
}


def get_secret(name: str, default: str = "") -> str:
    """Read secrets from environment variables or Streamlit secrets; never print them."""
    value = os.getenv(name, "")
    if value:
        return value
    try:
        return str(st.secrets.get(name, default))
    except Exception:
        return default


def make_llm_client() -> OpenAI:
    api_key = get_secret("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Set it as an environment variable or in "
            ".streamlit/secrets.toml. Do not paste API keys into the app or commit them."
        )
    return OpenAI(api_key=api_key, base_url=GROQ_BASE_URL, timeout=90.0, max_retries=2)


def normalize_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def query_terms(text: str, limit: int = 10) -> list[str]:
    """Extract useful lexical terms without treating this as a biomedical entity linker."""
    raw = re.findall(r"[A-Za-z0-9][A-Za-z0-9+./'-]*", text or "")
    terms: list[str] = []
    seen: set[str] = set()
    for token in raw:
        term = token.strip(".,;:")
        low = term.lower()
        if len(low) < 3 or low in STOPWORDS or low in seen:
            continue
        seen.add(low)
        terms.append(term)
        if len(terms) >= limit:
            break
    return terms


def build_pmc_queries(text: str) -> list[str]:
    """
    Return a short, broad-to-narrow query sequence.
    Uses the full phrase plus OR-expanded concepts and a broader AND fallback.
    """
    phrase = normalize_text(text)
    terms = query_terms(phrase, limit=8)
    queries: list[str] = []
    if phrase:
        # Phrase search helps preserve relationships expressed in a short claim.
        queries.append(f'"{phrase}"')
    groups = []
    for term in terms[:5]:
        variants = [term]
        variants.extend(SYNONYMS.get(term.lower(), []))
        # Keep query strings manageable and quote each alternative.
        variants = list(dict.fromkeys(v for v in variants if v))
        groups.append("(" + " OR ".join(f'"{v}"' for v in variants[:3]) + ")")
    if len(groups) >= 2:
        queries.append(" AND ".join(groups[:4]))
    if terms:
        queries.append(" OR ".join(f'"{t}"' for t in terms[:4]))
    return list(dict.fromkeys(q for q in queries if q))


def normalize_pmcid(raw: str | None) -> str:
    value = normalize_text(raw)
    if not value:
        return ""
    value = re.sub(r"^PMC", "", value, flags=re.I)
    if not value.isdigit():
        return ""
    return f"PMC{value}"


def local_name(node: ET.Element) -> str:
    """Return an XML tag's local name, whether or not it uses a namespace."""
    return node.tag.split("}")[-1].split(":")[-1]


def first_descendant(node: ET.Element, name: str) -> ET.Element | None:
    """Namespace-tolerant equivalent of find('.//name'), including node itself."""
    target = name.lower()
    for candidate in node.iter():
        if local_name(candidate).lower() == target:
            return candidate
    return None


def extract_article_sections(article: ET.Element) -> list[dict[str, str]]:
    """Extract body paragraphs and abstract text from namespaced or plain JATS XML."""
    passages: list[dict[str, str]] = []

    def walk(node: ET.Element, heading: str = "") -> None:
        current_heading = heading
        for child in list(node):
            tag = local_name(child).lower()
            if tag == "title":
                title = normalize_text(" ".join(child.itertext()))
                if title:
                    current_heading = title
            elif tag == "p":
                text = normalize_text(" ".join(child.itertext()))
                if len(text) >= 60:
                    passages.append({"text": text, "section": current_heading})
            else:
                walk(child, current_heading)

    body = first_descendant(article, "body")
    if body is not None:
        walk(body, "")
    abstract = first_descendant(article, "abstract")
    if abstract is not None:
        abstract_text = normalize_text(" ".join(abstract.itertext()))
        if abstract_text:
            passages.insert(0, {"text": abstract_text, "section": "Abstract"})

    seen: set[tuple[str, str]] = set()
    unique: list[dict[str, str]] = []
    for passage in passages:
        key = (passage["section"], passage["text"])
        if key not in seen:
            seen.add(key)
            unique.append(passage)
    return unique


def search_pmc(
    query_text: str, max_articles: int, email: str
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """
    Search PMC, fetch full-text XML, and return diagnostic logs plus actual search hits.
    Search hits are kept separate from successfully parsed articles so a fetch/parse
    failure cannot masquerade as a zero-result search.
    """
    Entrez.email = email
    Entrez.tool = "ExplainableBiomedicalRAGPrototype"
    # NCBI permits about 3 requests/second without an API key; respect that limit.
    Entrez.api_key = get_secret("NCBI_API_KEY") or None
    queries = build_pmc_queries(query_text)
    found_ids: list[str] = []
    search_log: list[str] = []
    last_error = ""

    for query in queries:
        try:
            with Entrez.esearch(
                db="pmc", term=query, retmax=max_articles, sort="relevance"
            ) as handle:
                result = Entrez.read(handle)
            ids = [str(x) for x in result.get("IdList", [])]
            search_log.append(f"ESearch OK: {len(ids)} record(s) for query: {query}")
            for record_id in ids:
                if record_id not in found_ids:
                    found_ids.append(record_id)
            if len(found_ids) >= max_articles:
                break
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            search_log.append(f"ESearch ERROR for query [{query}]: {last_error}")
        finally:
            time.sleep(0.36 if not get_secret("NCBI_API_KEY") else 0.12)

    found_ids = found_ids[:max_articles]
    searched_pmcids = [normalize_pmcid(x) for x in found_ids]
    searched_pmcids = [x for x in searched_pmcids if x]
    search_log.append(
        "Unique PMC search-result IDs: " + (", ".join(searched_pmcids) if searched_pmcids else "none")
    )

    articles: list[dict[str, Any]] = []
    fetched_ids: set[str] = set()

    def parse_xml_payload(xml_data: Any, batch_ids: list[str], batch_label: str) -> None:
        try:
            if isinstance(xml_data, bytes):
                xml_text = xml_data.decode("utf-8", errors="replace")
            else:
                xml_text = str(xml_data)
            root = ET.fromstring(xml_text)
        except Exception as exc:
            search_log.append(
                f"XML PARSE ERROR for {batch_label}: {type(exc).__name__}: {exc}"
            )
            return

        article_nodes = [node for node in root.iter() if local_name(node).lower() == "article"]
        if local_name(root).lower() == "article" and root not in article_nodes:
            article_nodes.insert(0, root)
        if not article_nodes:
            search_log.append(
                f"XML parsed for {batch_label}, but no <article> element was found "
                f"(root tag: {local_name(root)})."
            )
            return

        parsed_count = 0
        for article in article_nodes:
            pmc_node = None
            for node in article.iter():
                if local_name(node).lower() == "article-id":
                    pub_type = next(
                        (value for key, value in node.attrib.items()
                         if key.split("}")[-1].lower() == "pub-id-type"),
                        ""
                    )
                    if str(pub_type).lower() in {"pmc", "pmcid"}:
                        pmc_node = node
                        break
            pmcid = normalize_pmcid(pmc_node.text if pmc_node is not None else "")
            if not pmcid:
                search_log.append(
                    f"Article in {batch_label} had no explicit PMC article ID; skipped safely."
                )
                continue

            title_node = first_descendant(article, "article-title")
            title = (
                normalize_text(" ".join(title_node.itertext()))
                if title_node is not None else "Untitled article"
            )
            passages = extract_article_sections(article)
            fetched_ids.add(pmcid)
            if not passages:
                search_log.append(
                    f"FETCH OK: {pmcid} — title found, but no abstract/body paragraphs were extracted."
                )
                continue
            articles.append({
                "pmcid": pmcid,
                "title": title,
                "url": f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
                "passages": passages,
            })
            parsed_count += 1
            search_log.append(
                f"EXTRACTION OK: {pmcid} — {len(passages)} passage(s), title: {title[:100]}"
            )
        search_log.append(f"Parsed {parsed_count} usable article(s) from {batch_label}.")

    for start in range(0, len(found_ids), 5):
        batch = found_ids[start:start + 5]
        batch_label = "Entrez IDs " + ",".join(batch)
        try:
            with Entrez.efetch(
                db="pmc", id=",".join(batch), rettype="full", retmode="xml"
            ) as handle:
                xml_data = handle.read()
            parse_xml_payload(xml_data, batch, batch_label)
        except Exception as exc:
            search_log.append(
                f"EFetch ERROR for {batch_label}: {type(exc).__name__}: {exc}. "
                "Retrying IDs individually."
            )
            # Isolate bad IDs/batches so one malformed response does not hide other articles.
            for record_id in batch:
                try:
                    with Entrez.efetch(
                        db="pmc", id=record_id, rettype="full", retmode="xml"
                    ) as handle:
                        xml_data = handle.read()
                    parse_xml_payload(xml_data, [record_id], f"Entrez ID {record_id}")
                except Exception as single_exc:
                    search_log.append(
                        f"EFetch ERROR for Entrez ID {record_id}: "
                        f"{type(single_exc).__name__}: {single_exc}"
                    )
                time.sleep(0.12)
        time.sleep(0.12)

    unique: dict[str, dict[str, Any]] = {}
    for article in articles:
        unique[article["pmcid"]] = article

    usable_pmcids = sorted(unique.keys())
    search_log.append(
        "Usable full-text PMC articles: " + (", ".join(usable_pmcids) if usable_pmcids else "none")
    )
    if not found_ids and last_error:
        search_log.append(f"Last ESearch error: {last_error}")
    elif found_ids and not unique:
        search_log.append(
            "DIAGNOSIS: PMC search returned records, but none yielded usable passages. "
            "Inspect EFetch, XML parse, article-ID, and extraction log entries above."
        )
    elif not found_ids and not last_error:
        search_log.append(
            "DIAGNOSIS: all PMC search queries returned zero records. "
            "Try broader biomedical query terms or inspect the generated query strings."
        )
    return list(unique.values()), search_log, searched_pmcids


def rank_passages(query: str, articles: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    """Rank passages for one claim only; IDs are assigned later after evidence merging."""
    candidates: list[dict[str, Any]] = []
    for article in articles:
        for passage in article["passages"]:
            candidates.append({
                "pmcid": article["pmcid"],
                "title": article["title"],
                "url": article["url"],
                "section": passage.get("section", ""),
                "text": passage["text"],
            })
    if not candidates:
        return []
    try:
        corpus = [query] + [
            f"{p['title']} {p['section']} {p['text']}" for p in candidates
        ]
        vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), max_features=50000,
            sublinear_tf=True,
        )
        matrix = vectorizer.fit_transform(corpus)
        scores = cosine_similarity(matrix[0:1], matrix[1:]).ravel()
        for item, score in zip(candidates, scores):
            item["retrieval_score"] = float(score)
    except ValueError:
        for item in candidates:
            item["retrieval_score"] = 0.0
    candidates.sort(key=lambda p: p["retrieval_score"], reverse=True)
    # Avoid silently presenting unrelated zero-overlap passages as strong evidence.
    return [p for p in candidates[:top_k] if p.get("retrieval_score", 0.0) > 0.0]


def retrieve_evidence_for_claims(
    claims: list[dict[str, Any]], max_articles: int, passages_per_claim: int, email: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Search and rank separately for every claim. Each claim gets its own evidence list;
    a global union is created only after per-claim ranking is complete.
    """
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    claim_evidence: dict[str, dict[str, Any]] = {}
    for claim_item in claims:
        claim_id = str(claim_item.get("claim_id", ""))
        claim = normalize_text(claim_item.get("claim", ""))
        if not claim:
            continue
        try:
            articles, search_log, searched_pmcids = search_pmc(
                claim, max_articles=max_articles, email=email
            )
            ranked = rank_passages(claim, articles, passages_per_claim)
        except Exception as exc:
            articles, search_log, searched_pmcids, ranked = [], [f"Retrieval error: {type(exc).__name__}: {exc}"], [], []
        selected = []
        for passage in ranked:
            key = (passage["pmcid"], passage["text"])
            if key not in merged:
                merged[key] = dict(passage, source_id="")
            selected.append(key)
        claim_evidence[claim_id] = {
            "claim": claim,
            "searched_pmcids": searched_pmcids,
            "usable_article_pmcids": [a["pmcid"] for a in articles],
            "search_log": search_log,
            "selected_keys": selected,
        }

    # Stable source IDs are assigned once after unioning the per-claim selections.
    all_passages = list(merged.values())
    for idx, passage in enumerate(all_passages, start=1):
        passage["source_id"] = f"S{idx}"
    key_to_source = {
        (p["pmcid"], p["text"]): p["source_id"] for p in all_passages
    }
    for item in claim_evidence.values():
        item["source_ids"] = [
            key_to_source[key] for key in item.pop("selected_keys", [])
            if key in key_to_source
        ]
    return all_passages, claim_evidence


def parse_json_response(raw: str, fallback: dict[str, Any]) -> dict[str, Any]:
    """Parse a JSON object, including common Markdown wrappers."""
    raw = (raw or "").strip()
    if not raw:
        return dict(fallback)
    candidates = [raw]
    unfenced = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", raw, flags=re.I).strip()
    if unfenced and unfenced != raw:
        candidates.append(unfenced)
    for candidate in candidates:
        try:
            value = json.loads(candidate)
            if isinstance(value, dict):
                return value
        except (json.JSONDecodeError, TypeError):
            pass
        start = candidate.find("{")
        if start < 0:
            continue
        depth = 0
        in_string = False
        escaped = False
        for idx in range(start, len(candidate)):
            ch = candidate[idx]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
            else:
                if ch == '"':
                    in_string = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            value = json.loads(candidate[start:idx + 1])
                            if isinstance(value, dict):
                                return value
                        except json.JSONDecodeError:
                            break
    return dict(fallback)


def call_llm(
    client: OpenAI, model: str, system_prompt: str, user_prompt: str,
    max_tokens: int = 1800,
) -> str:
    response = client.chat.completions.create(
        model=model,
        temperature=0.1,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return response.choices[0].message.content or ""


def generate_initial_answer(client: OpenAI, model: str, question: str) -> dict[str, Any]:
    """Generate the answer and atomic claims before any PMC search."""
    system = """You are a biomedical question-answering assistant.
Answer the user's question from your existing knowledge. Do not claim you have searched
or verified literature. State uncertainty clearly. Return ONLY JSON:
{
  "initial_answer": "direct answer",
  "claims": [{"claim": "one atomic, independently verifiable factual claim"}],
  "uncertainties": ["important limitation"]
}
Use concise factual claims. Do not include citations at this stage."""
    raw = call_llm(
        client, model, system,
        f"BIOMEDICAL QUESTION:\n{question}\n\nGenerate the initial answer and atomic claims as JSON.",
        max_tokens=1800,
    )
    data = parse_json_response(
        raw,
        {"initial_answer": raw, "claims": [], "uncertainties": ["Could not parse structured claims."]},
    )
    answer = normalize_text(data.get("initial_answer") or data.get("answer") or data.get("response"))
    raw_claims = data.get("claims", data.get("key_claims", data.get("facts", [])))
    if isinstance(raw_claims, str):
        raw_claims = [raw_claims]
    normalized: list[dict[str, Any]] = []
    if isinstance(raw_claims, list):
        for item in raw_claims:
            value = item if isinstance(item, str) else (
                item.get("claim") or item.get("text") or item.get("statement")
                if isinstance(item, dict) else ""
            )
            value = normalize_text(value)
            if value:
                normalized.append({"claim_id": f"C{len(normalized) + 1}", "claim": value})
    uncertainties = data.get("uncertainties", [])
    if not isinstance(uncertainties, list):
        uncertainties = []
    if not normalized and answer:
        normalized = [{"claim_id": "C1", "claim": answer}]
        uncertainties.append("The model did not return atomic claims; the answer is treated as one provisional claim.")
    return {"initial_answer": answer, "claims": normalized, "uncertainties": uncertainties}


def validate_verification(
    raw_result: dict[str, Any],
    claims: list[dict[str, Any]],
    claim_evidence: dict[str, Any],
) -> dict[str, Any]:
    """
    Deterministically validate schema, allowed labels, claim coverage and source IDs.
    A model cannot cite evidence that was not retrieved for that particular claim.
    """
    raw_items = raw_result.get("verifications", [])
    if not isinstance(raw_items, list):
        raw_items = []
    by_claim = {}
    for item in raw_items:
        if isinstance(item, dict):
            cid = str(item.get("claim_id", "")).strip()
            if cid:
                by_claim[cid] = item
    normalized = []
    for claim_item in claims:
        cid = str(claim_item["claim_id"])
        allowed_ids = set(claim_evidence.get(cid, {}).get("source_ids", []))
        item = by_claim.get(cid, {})
        label_raw = normalize_text(item.get("label", "")).lower()
        label = LABEL_ALIASES.get(label_raw, "Unsupported")
        ids = item.get("evidence_source_ids", item.get("supporting_source_ids", []))
        if not isinstance(ids, list):
            ids = []
        valid_ids = list(dict.fromkeys(
            str(source_id) for source_id in ids if str(source_id) in allowed_ids
        ))
        invalid_ids = [str(source_id) for source_id in ids if str(source_id) not in allowed_ids]
        explanation = normalize_text(item.get("explanation", ""))
        if not item:
            explanation = "No valid verification record was returned."
        if not allowed_ids:
            # Retrieval failure/empty evidence is not a scientific finding about the claim.
            label = "Inconclusive"
            explanation = (
                "No usable claim-specific PMC evidence was retrieved. This claim was not "
                "assessed; absence of retrieved evidence does not show that the claim is false "
                "or unsupported in the literature."
            )
        elif label in {"Supported", "Partially supported", "Contradicted"} and not valid_ids:
            # No evidence means the model's substantive label cannot be trusted.
            label = "Unsupported"
            explanation = (
                (explanation + " ") if explanation else ""
            ) + "No valid claim-specific evidence source was supplied; downgraded to Unsupported."
        normalized.append({
            "claim_id": cid,
            "claim": claim_item["claim"],
            "label": label,
            "explanation": explanation or "No explanation was returned.",
            "evidence_source_ids": valid_ids,
            "invalid_source_ids_rejected": invalid_ids,
        })
    return {
        "verifications": normalized,
        "overall_note": normalize_text(raw_result.get("overall_note", "")),
    }


def verify_claims(
    client: OpenAI, model: str, claims: list[dict[str, Any]],
    passages: list[dict[str, Any]], claim_evidence: dict[str, Any],
) -> dict[str, Any]:
    """Verify each claim against only passages retrieved for that claim."""
    source_map = {p["source_id"]: p for p in passages}
    verification_items = []
    for claim_item in claims:
        cid = claim_item["claim_id"]
        evidence_ids = claim_evidence.get(cid, {}).get("source_ids", [])
        evidence = "\n\n".join(
            f"[{sid}] {source_map[sid]['title']} ({source_map[sid]['pmcid']}; "
            f"{source_map[sid]['section'] or 'section not specified'})\n"
            f"{source_map[sid]['text'][:2200]}"
            for sid in evidence_ids if sid in source_map
        )
        system = """You are a biomedical evidence verifier. Verify ONLY the single claim below
against the supplied passages. Do not use outside knowledge. Evidence must support the whole
claim, including population, direction, and causal wording.
Labels:
- Supported: passages directly support the entire claim.
- Partially supported: evidence supports only part or the claim is broader than the evidence.
- Unsupported: evidence does not establish the claim.
- Contradicted: a passage directly conflicts with the claim.
Absence of evidence is not proof of falsity. Return ONLY JSON:
{"claim_id":"C1","label":"Supported|Partially supported|Unsupported|Contradicted",
 "explanation":"brief reasoning","evidence_source_ids":["S1"]}
Use only source IDs supplied for this claim. If no evidence passages were supplied, return Inconclusive and []. If passages exist but do not establish the claim, return Unsupported."""
        user = (
            f"CLAIM ID: {cid}\nCLAIM: {claim_item['claim']}\n\n"
            f"CLAIM-SPECIFIC PMC EVIDENCE:\n{evidence or 'No evidence passages were retrieved for this claim.'}\n\n"
            "Verify this claim independently. Return the required JSON object."
        )
        try:
            raw = call_llm(client, model, system, user, max_tokens=700)
            parsed = parse_json_response(raw, {})
            if parsed:
                verification_items.append(parsed)
        except Exception as exc:
            verification_items.append({
                "claim_id": cid, "label": "Unsupported",
                "explanation": f"Verifier call failed: {exc}",
                "evidence_source_ids": [],
            })
    return validate_verification(
        {"verifications": verification_items}, claims, claim_evidence
    )


def revise_answer_from_verification(
    client: OpenAI, model: str, question: str, initial_answer: str,
    claims: list[dict[str, Any]], verification: dict[str, Any],
    passages: list[dict[str, Any]],
) -> dict[str, Any]:
    """Create structured answer segments; render citations only after deterministic validation."""
    source_map = {p["source_id"]: p for p in passages}
    verifications = verification.get("verifications", [])
    safe_records = []
    for item in verifications:
        safe_records.append({
            "claim_id": item["claim_id"],
            "claim": item["claim"],
            "label": item["label"],
            "explanation": item["explanation"],
            "evidence_source_ids": item["evidence_source_ids"],
            "evidence": [
                {
                    "source_id": sid,
                    "title": source_map[sid]["title"],
                    "pmcid": source_map[sid]["pmcid"],
                    "url": source_map[sid]["url"],
                    "text": source_map[sid]["text"][:1600],
                }
                for sid in item["evidence_source_ids"] if sid in source_map
            ],
        })
    system = """Revise a biomedical answer using ONLY the claim-verification records below.
Do not state Unsupported or Inconclusive claims as facts. Preserve uncertainty and do not infer that an
unsupported claim is false. Correct a Contradicted claim only if the evidence supports the
correction; otherwise say the evidence conflicts with the initial statement. Narrow partially
supported claims. Every factual segment must cite one or more supplied evidence_source_ids
that belong to its associated claim. Return ONLY JSON:
{"final_answer":"readable revised answer with no invented citations",
 "segments":[{"text":"one factual sentence or concise segment",
              "claim_ids":["C1"],"source_ids":["S1"]}],
 "important_caveats":["limitations"],
 "verification_outcome":"short summary"}
Do not invent source IDs, article metadata, or references."""
    user = (
        f"QUESTION:\n{question}\n\nINITIAL ANSWER:\n{initial_answer}\n\n"
        f"VERIFIED CLAIMS AND CLAIM-SPECIFIC EVIDENCE:\n{json.dumps(safe_records, ensure_ascii=False)}\n\n"
        "Write a conservative evidence-checked answer and structured segments."
    )
    try:
        raw = call_llm(client, model, system, user, max_tokens=1600)
        data = parse_json_response(raw, {})
    except Exception as exc:
        data = {}
        error = str(exc)
    else:
        error = ""

    verified_by_id = {v["claim_id"]: v for v in verifications}
    safe_segments = []
    raw_segments = data.get("segments", []) if isinstance(data.get("segments", []), list) else []
    for segment in raw_segments:
        if not isinstance(segment, dict):
            continue
        text = normalize_text(segment.get("text", ""))
        claim_ids = segment.get("claim_ids", [])
        source_ids = segment.get("source_ids", [])
        if not isinstance(claim_ids, list) or not isinstance(source_ids, list) or not text:
            continue
        valid_sources = []
        valid_claims = []
        for cid in claim_ids:
            cid = str(cid)
            record = verified_by_id.get(cid)
            if not record:
                continue
            allowed = set(record.get("evidence_source_ids", []))
            # Final answer can cite only sources already validated for that claim.
            for sid in source_ids:
                sid = str(sid)
                if sid in allowed and sid in source_map and sid not in valid_sources:
                    valid_sources.append(sid)
            if any(sid in allowed for sid in valid_sources):
                valid_claims.append(cid)
        if not valid_sources:
            # Never display an uncited generated factual segment as evidence-checked.
            continue
        safe_segments.append({
            "text": text,
            "claim_ids": valid_claims,
            "source_ids": valid_sources,
        })

    # If the revision model's structure is invalid, use claim-level verified statements
    # rather than silently showing its free-form answer without traceable citations.
    if not safe_segments:
        for record in verifications:
            if record["label"] not in {"Supported", "Partially supported"}:
                continue
            valid_sources = [
                sid for sid in record["evidence_source_ids"] if sid in source_map
            ]
            if valid_sources:
                safe_segments.append({
                    "text": record["claim"],
                    "claim_ids": [record["claim_id"]],
                    "source_ids": valid_sources,
                })

    return {
        "final_answer": normalize_text(data.get("final_answer", "")),
        "segments": safe_segments,
        "important_caveats": data.get("important_caveats", [])
            if isinstance(data.get("important_caveats", []), list) else [],
        "verification_outcome": normalize_text(data.get("verification_outcome", "")) or (
            "Revision model failed; displaying only claim-level statements with validated evidence."
            if error or not data else "Answer revised with citation validation."
        ),
        "revision_error": error,
    }


def render_cited_answer(final_data: dict[str, Any], passages: list[dict[str, Any]]) -> None:
    source_map = {p["source_id"]: p for p in passages}
    segments = final_data.get("segments", [])
    if not segments:
        st.warning(
            "No final-answer segments passed citation validation. The initial answer remains "
            "unverified; inspect the claim-level results and retrieved evidence below."
        )
        return
    for segment in segments:
        st.markdown(segment["text"])
        citations = []
        for sid in segment["source_ids"]:
            passage = source_map.get(sid)
            if passage:
                citations.append(f"[{sid}]({passage['url']})")
        if citations:
            st.caption("Evidence: " + " · ".join(citations))


def make_evaluation_template() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "question": "What is the association between PD-L1 expression and ICI response in TNBC?",
            "claim": "Higher PD-L1 expression is associated with response to a specified ICI regimen in a defined TNBC setting.",
            "gold_label": "Partially supported",
            "relevant_pmcids": "PMC123456;PMC234567",
        }
    ])


def compute_retrieval_metrics(retrieved_pmcids: list[str], relevant_pmcids: list[str], k: int = 5) -> dict[str, float]:
    retrieved = retrieved_pmcids[:k]
    relevant = set(relevant_pmcids)
    hits = [1 if item in relevant else 0 for item in retrieved]
    hit_at_k = float(any(hits))
    precision_at_k = sum(hits) / k if k else 0.0
    reciprocal_rank = 0.0
    for rank, hit in enumerate(hits, start=1):
        if hit:
            reciprocal_rank = 1.0 / rank
            break
    return {"Hit@5": hit_at_k, "Precision@5": precision_at_k, "RR@5": reciprocal_rank}


def run_manual_evaluation(
    df: pd.DataFrame, client: OpenAI, model: str, email: str,
    max_articles: int, passages_per_claim: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run the same claim retrieval/verifier pipeline against human-annotated claims."""
    required = {"question", "claim", "gold_label", "relevant_pmcids"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Evaluation CSV is missing required columns: {', '.join(sorted(missing))}")
    rows = []
    labels_gold, labels_pred = [], []
    for idx, row in df.iterrows():
        question = normalize_text(row.get("question", ""))
        claim = normalize_text(row.get("claim", ""))
        gold_label = LABEL_ALIASES.get(normalize_text(row.get("gold_label", "")).lower())
        if not claim or gold_label not in VALID_LABELS:
            rows.append({"row": idx + 1, "claim": claim, "status": "Skipped: empty claim or invalid gold_label"})
            continue
        claim_item = {"claim_id": f"C{idx + 1}", "claim": claim}
        passages, claim_evidence = retrieve_evidence_for_claims(
            [claim_item], max_articles=max_articles,
            passages_per_claim=passages_per_claim, email=email,
        )
        verification = verify_claims(client, model, [claim_item], passages, claim_evidence)
        pred = verification["verifications"][0]["label"]
        gold_pmcids = [
            normalize_pmcid(x.strip()) for x in re.split(r"[;,|]", normalize_text(row.get("relevant_pmcids", "")))
            if x.strip()
        ]
        retrieved_pmcids = []
        for sid in claim_evidence.get(claim_item["claim_id"], {}).get("source_ids", []):
            passage = next((p for p in passages if p["source_id"] == sid), None)
            if passage and passage["pmcid"] not in retrieved_pmcids:
                retrieved_pmcids.append(passage["pmcid"])
        retrieval = compute_retrieval_metrics(retrieved_pmcids, gold_pmcids, 5) if gold_pmcids else {
            "Hit@5": float("nan"), "Precision@5": float("nan"), "RR@5": float("nan")
        }
        rows.append({
            "row": idx + 1,
            "question": question,
            "claim": claim,
            "gold_label": gold_label,
            "predicted_label": pred,
            "correct": pred == gold_label,
            "relevant_pmcids": ";".join(gold_pmcids),
            "retrieved_pmcids": ";".join(retrieved_pmcids),
            **retrieval,
            "evidence_source_ids": ";".join(verification["verifications"][0]["evidence_source_ids"]),
        })
        labels_gold.append(gold_label)
        labels_pred.append(pred)

    results_df = pd.DataFrame(rows)
    if labels_gold:
        report = classification_report(
            labels_gold, labels_pred,
            labels=sorted(VALID_LABELS), output_dict=True, zero_division=0,
        )
        macro = precision_recall_fscore_support(
            labels_gold, labels_pred, labels=sorted(VALID_LABELS),
            average="macro", zero_division=0,
        )
        summary = {
            "n_annotated_claims": len(labels_gold),
            "accuracy": accuracy_score(labels_gold, labels_pred),
            "macro_precision": macro[0],
            "macro_recall": macro[1],
            "macro_f1": macro[2],
            "classification_report": report,
            "confusion_matrix": confusion_matrix(
                labels_gold, labels_pred, labels=sorted(VALID_LABELS)
            ).tolist(),
            "label_order": sorted(VALID_LABELS),
        }
    else:
        summary = {"n_annotated_claims": 0, "note": "No valid annotated claims were evaluated."}
    return results_df, summary


def main() -> None:
    st.title(APP_TITLE)
    st.caption(
        "Initial LLM answer → claim-specific PMC retrieval → evidence verification → "
        "citation-validated revision."
    )
    st.warning(
        "Research prototype only — not for diagnosis or treatment decisions. "
        "Automated labels are model judgments against retrieved passages, not medical ground truth."
    )

    with st.sidebar:
        st.header("Configuration")
        model = st.text_input("Groq model ID", value=get_secret("LLM_MODEL", DEFAULT_MODEL))
        max_articles = st.slider("Maximum PMC articles per claim", min_value=3, max_value=15, value=8)
        passages_per_claim = st.slider("Evidence passages retained per claim", min_value=1, max_value=8, value=4)
        ncbi_email = st.text_input("NCBI contact email", value=get_secret("NCBI_EMAIL", ""))
        st.caption("API key is read from GROQ_API_KEY in environment variables or Streamlit secrets.")
        st.caption("Optional NCBI_API_KEY can be set for higher NCBI request limits. API keys are never displayed or exported.")

    answer_tab, evaluation_tab = st.tabs(["Ask a biomedical question", "Research evaluation"])

    with answer_tab:
        question = st.text_area(
            "Biomedical question",
            placeholder="Example: How does PD-L1 expression relate to immune checkpoint inhibitor response in TNBC?",
            height=110,
        )
        run = st.button("Generate answer, retrieve evidence and verify", type="primary", use_container_width=True)
        if run:
            if len(question.strip()) < 8:
                st.error("Enter a more specific biomedical question.")
                st.stop()
            if not ncbi_email or "@" not in ncbi_email:
                st.error("Enter a valid contact email for NCBI E-utilities.")
                st.stop()
            try:
                client = make_llm_client()
                with st.spinner("Step 1/4: Generating the initial answer and atomic claims..."):
                    answer_data = generate_initial_answer(client, model, question)
                if not answer_data["claims"]:
                    st.error("No structured claims were produced. Check the model ID and try again.")
                    st.stop()

                # Display initial answer before the literature retrieval step starts.
                st.subheader("Initial LLM answer — before evidence verification")
                st.markdown(answer_data["initial_answer"] or "No initial answer returned.")
                st.warning("This is an unverified initial answer; the literature search has not yet validated it.")
                with st.expander("Atomic claims extracted from the initial answer", expanded=True):
                    for item in answer_data["claims"]:
                        st.markdown(f"**{item['claim_id']}** — {item['claim']}")

                with st.status("Step 2/4: Retrieving PMC evidence independently for each claim...", expanded=True) as status:
                    passages, claim_evidence = retrieve_evidence_for_claims(
                        answer_data["claims"], max_articles, passages_per_claim, ncbi_email
                    )
                    st.write(f"Claims: {len(answer_data['claims'])}")
                    st.write(f"Unique evidence passages: {len(passages)}")
                    status.update(
                        label="Claim-specific retrieval complete" if passages else "No usable PMC evidence retrieved",
                        state="complete" if passages else "error",
                    )

                if not passages:
                    # Do not ask an LLM to turn a retrieval outage into a claim about the literature.
                    verification = {
                        "verifications": [
                            {
                                "claim_id": item["claim_id"],
                                "claim": item["claim"],
                                "label": "Inconclusive",
                                "explanation": (
                                    "No usable PMC evidence was retrieved. This claim was not "
                                    "assessed; retrieval failure is not evidence that the claim is false."
                                ),
                                "evidence_source_ids": [],
                                "invalid_source_ids_rejected": [],
                            }
                            for item in answer_data["claims"]
                        ],
                        "overall_note": "Verification was not possible because retrieval returned no usable passages.",
                    }
                    final_data = {
                        "final_answer": (
                            "Verification inconclusive: the retrieval pipeline returned no usable "
                            "PMC evidence passages. The initial answer remains unverified. This run "
                            "does not establish that its claims are false or unsupported by the literature."
                        ),
                        "segments": [],
                        "important_caveats": [
                            "Inspect claim-specific retrieval diagnostics before interpreting any claim label.",
                            "No evidence retrieved is not equivalent to evidence of absence.",
                        ],
                        "verification_outcome": "Inconclusive — no usable PMC evidence retrieved.",
                        "revision_error": "",
                    }
                else:
                    with st.spinner("Step 3/4: Verifying each claim against its own evidence..."):
                        verification = verify_claims(
                            client, model, answer_data["claims"], passages, claim_evidence
                        )

                    with st.spinner("Step 4/4: Revising answer and validating citations..."):
                        final_data = revise_answer_from_verification(
                            client, model, question, answer_data["initial_answer"],
                            answer_data["claims"], verification, passages,
                        )

                st.subheader("Evidence-checked response")
                render_cited_answer(final_data, passages)
                if final_data.get("verification_outcome"):
                    st.caption("Outcome: " + final_data["verification_outcome"])
                if final_data.get("important_caveats"):
                    with st.expander("Caveats", expanded=True):
                        for caveat in final_data["important_caveats"]:
                            st.write("- " + str(caveat))
                if answer_data.get("uncertainties"):
                    with st.expander("Initial-answer uncertainties"):
                        for uncertainty in answer_data["uncertainties"]:
                            st.write("- " + str(uncertainty))

                st.subheader("Claim-level verification")
                verifications = verification.get("verifications", [])
                if verifications:
                    table_df = pd.DataFrame(verifications)
                    table_df["evidence_source_ids"] = table_df["evidence_source_ids"].apply(
                        lambda values: ", ".join(values) if isinstance(values, list) else str(values)
                    )
                    table_df["invalid_source_ids_rejected"] = table_df["invalid_source_ids_rejected"].apply(
                        lambda values: ", ".join(values) if isinstance(values, list) else str(values)
                    )
                    st.dataframe(table_df, use_container_width=True, hide_index=True)
                else:
                    st.info("No structured verification records were returned.")

                st.subheader("Claim-specific retrieval")
                for item in answer_data["claims"]:
                    cid = item["claim_id"]
                    details = claim_evidence.get(cid, {})
                    with st.expander(f"{cid}: {item['claim']}"):
                        st.write("PMC search-result IDs:", ", ".join(details.get("searched_pmcids", [])) or "None")
                        st.write("Usable full-text articles:", ", ".join(details.get("usable_article_pmcids", [])) or "None")
                        st.write("Selected source IDs:", ", ".join(details.get("source_ids", [])) or "None")
                        for log_item in details.get("search_log", []):
                            st.caption(log_item)

                st.subheader("Retrieved evidence passages")
                source_map = {p["source_id"]: p for p in passages}
                for passage in passages:
                    title = (
                        f"[{passage['source_id']}] {passage['title']} — {passage['pmcid']} "
                        f"(TF-IDF {passage.get('retrieval_score', 0):.3f})"
                    )
                    with st.expander(title):
                        st.write(passage["text"])
                        st.caption("Section: " + (passage.get("section") or "Not specified"))
                        st.markdown(f"[Open article in PMC]({passage['url']})")

                export = {
                    "question": question,
                    "pipeline_order": [
                        "initial_answer_and_claims", "claim_specific_pmc_retrieval",
                        "claim_verification", "citation_validated_revision",
                    ],
                    "model": model,
                    "initial_answer": answer_data,
                    "claim_evidence": claim_evidence,
                    "passages": passages,
                    "verification": verification,
                    "evidence_checked_response": final_data,
                }
                st.download_button(
                    "Download this run as JSON",
                    data=json.dumps(export, ensure_ascii=False, indent=2),
                    file_name="biomedical_rag_run.json",
                    mime="application/json",
                    use_container_width=True,
                )
            except Exception as exc:
                st.error(f"The pipeline could not complete: {exc}")
                st.info(
                    "Check the Groq API key, configured model, NCBI contact email, internet connection, "
                    "and current provider limits. The key is intentionally not displayed."
                )

    with evaluation_tab:
        st.markdown(
            "Upload a manually reviewed CSV to evaluate claim-verification labels and retrieval against "
            "known relevant PMCIDs. This evaluation runs live PMC searches and LLM verification for each row."
        )
        template = make_evaluation_template()
        st.download_button(
            "Download evaluation CSV template",
            data=template.to_csv(index=False).encode("utf-8"),
            file_name="biomedical_rag_evaluation_template.csv",
            mime="text/csv",
        )
        st.caption(
            "Required columns: question, claim, gold_label, relevant_pmcids. "
            "Allowed gold labels: Supported, Partially supported, Unsupported, Contradicted, Inconclusive. "
            "Use real PMCIDs reviewed by a human; the example row is illustrative and must be replaced."
        )
        uploaded = st.file_uploader("Upload manually annotated evaluation CSV", type=["csv"])
        eval_button = st.button("Run benchmark evaluation", type="secondary")
        if eval_button:
            if uploaded is None:
                st.error("Upload an annotated CSV first.")
                st.stop()
            if not ncbi_email or "@" not in ncbi_email:
                st.error("Enter a valid contact email for NCBI in the sidebar.")
                st.stop()
            try:
                eval_df = pd.read_csv(uploaded).fillna("")
                client = make_llm_client()
                with st.spinner("Running live retrieval and claim verification for each annotated row..."):
                    results_df, summary = run_manual_evaluation(
                        eval_df, client, model, ncbi_email, max_articles, passages_per_claim
                    )
                st.subheader("Evaluation results")
                st.dataframe(results_df, use_container_width=True, hide_index=True)
                if summary.get("n_annotated_claims", 0):
                    metrics = st.columns(4)
                    metrics[0].metric("Annotated claims", summary["n_annotated_claims"])
                    metrics[1].metric("Accuracy", f"{summary['accuracy']:.3f}")
                    metrics[2].metric("Macro F1", f"{summary['macro_f1']:.3f}")
                    metrics[3].metric("Macro recall", f"{summary['macro_recall']:.3f}")
                    st.write("**Classification report**")
                    report = pd.DataFrame(summary["classification_report"]).T
                    st.dataframe(report, use_container_width=True)
                    st.write("**Confusion matrix** (label order shown below)")
                    st.caption(", ".join(summary["label_order"]))
                    st.dataframe(pd.DataFrame(summary["confusion_matrix"], index=summary["label_order"], columns=summary["label_order"]))
                    retrieval_cols = [c for c in ["Hit@5", "Precision@5", "RR@5"] if c in results_df.columns]
                    if retrieval_cols:
                        st.write("**Retrieval metrics**")
                        st.dataframe(results_df[retrieval_cols].mean(numeric_only=True).to_frame("mean").T)
                st.download_button(
                    "Download evaluation results CSV",
                    data=results_df.to_csv(index=False).encode("utf-8"),
                    file_name="biomedical_rag_evaluation_results.csv",
                    mime="text/csv",
                )
                st.download_button(
                    "Download evaluation summary JSON",
                    data=json.dumps(summary, ensure_ascii=False, indent=2),
                    file_name="biomedical_rag_evaluation_summary.json",
                    mime="application/json",
                )
            except Exception as exc:
                st.error(f"Evaluation failed: {exc}")


if __name__ == "__main__":
    main()
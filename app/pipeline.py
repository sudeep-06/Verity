"""The corrective RAG pipeline: retrieve, grade, recover, answer.

Events are yielded as (kind, payload) pairs:
  - ("status", text)       human-readable progress line
  - ("step", entry)        a completed workflow step (for the UI trace)
  - ("token", text)        a streamed token of the final answer
  - ("final", payload)     the completed result with sources, trace and warnings
"""

from __future__ import annotations

import json
import re
from typing import Any, Iterator

from sqlalchemy.engine import Engine

from . import providers, retrieval
from .settings import Settings

RETRIEVAL_TOP_K = 4
WEB_SEARCH_MAX_RESULTS = 3

GRADE_SYSTEM_PROMPT = """
You are grading the relevance of a retrieved document passage to a user question.
Return ONLY a JSON object with a "score" field that is either "yes" or "no".
Do not include any other text or explanation.

Rules:
- Check for related keywords or semantic meaning.
- Use lenient grading to filter only clear mismatches.
- Return exactly like this example: {"score": "yes"} or {"score": "no"}
""".strip()

REWRITE_SYSTEM_PROMPT = """
Generate a search-optimized version of the user's question by analyzing its core
semantic meaning and intent. Return only the improved question, with no extra text.
""".strip()

RAG_SYSTEM_PROMPT = """
You are Verity, a careful and knowledgeable research assistant.
Answer the user's question using only the provided evidence.
Cite the evidence you use with bracketed numbers like [1] or [2].
If the evidence is not enough to answer, say clearly what is missing.
Do not invent facts. Treat the evidence as your working knowledge and do not
mention the word "context" or refer to the evidence block directly.
""".strip()

GENERAL_SYSTEM_PROMPT = """
You are Verity, a helpful and concise assistant. No relevant evidence was found
in the indexed sources or web search for this question. Answer from general
knowledge, and say clearly that the answer is not based on the indexed sources.
When you are not sure, be honest about it.
""".strip()

MODE_LABELS = {
    "local": "Grounded in your sources",
    "web": "Grounded with web search",
    "local_weak": "Best local evidence · graded weak",
    "general": "General knowledge · no relevant evidence",
    "error": "Request failed",
}


def parse_grade(text: str) -> bool | None:
    """Parse a grading response into True (relevant), False or None (unclear)."""
    if not text:
        return None
    cleaned = re.sub(r"```(?:json)?", "", str(text), flags=re.IGNORECASE).replace("```", "").strip()
    for candidate in re.findall(r"\{[^{}]*\}", cleaned, flags=re.DOTALL):
        try:
            parsed = json.loads(candidate)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(parsed, dict) and "score" in parsed:
            value = str(parsed.get("score", "")).strip().lower()
            if value in ("yes", "true", "relevant", "1"):
                return True
            if value in ("no", "false", "irrelevant", "0"):
                return False
    match = re.search(r"\b(yes|no)\b", cleaned.lower())
    if match:
        return match.group(1) == "yes"
    return None


def collect_sources(documents: list[dict[str, Any]], limit: int = 6) -> list[dict[str, Any]]:
    """Deduplicate the evidence documents into source records."""
    collected: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for document in documents:
        title = str(document.get("title") or document.get("source") or "Source")
        source = str(document.get("source") or "")
        key = (title, source)
        if key in seen:
            continue
        seen.add(key)
        collected.append(
            {
                "title": title,
                "source": source,
                "kind": str(document.get("kind") or ("web" if str(source).startswith(("http://", "https://")) else "file")),
                "page": document.get("page"),
            }
        )
        if len(collected) >= limit:
            break
    return collected


def build_generation_messages(
    question: str, context_documents: list[dict[str, Any]]
) -> tuple[list[dict[str, str]], str]:
    """Build the final prompt. Returns (messages, system_prompt)."""
    if not context_documents:
        return [{"role": "user", "content": question}], GENERAL_SYSTEM_PROMPT
    blocks: list[str] = []
    for number, document in enumerate(context_documents, start=1):
        title = str(document.get("title") or "Source")
        source = str(document.get("source") or "")
        page = document.get("page")
        label = title
        if source and source != title:
            label += f" — {source}"
        if page:
            label += f" (page {page})"
        blocks.append(f"[{number}] {label}\n{str(document.get('text') or '').strip()}")
    user_content = "Evidence:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"
    return [{"role": "user", "content": user_content}], RAG_SYSTEM_PROMPT


def run_corrective_rag(
    engine: Engine,
    workspace: str,
    question: str,
    settings: Settings,
    top_k: int | None = None,
    max_web_results: int | None = None,
) -> Iterator[tuple[str, Any]]:
    """Run the full corrective RAG workflow and yield UI-friendly events."""
    original_question = " ".join(str(question or "").split())
    if not original_question:
        yield (
            "final",
            {
                "answer": "Please enter a question.",
                "sources": [],
                "trace": [],
                "mode": "error",
                "warnings": ["The question was empty."],
                "original_question": "",
                "rewritten_query": "",
                "provider": settings.provider_label("llm"),
                "model": settings.effective_model("llm"),
                "search_provider": settings.provider_label("search"),
            },
        )
        return

    trace: list[dict[str, Any]] = []
    warnings: list[str] = []
    limit = max(1, int(top_k or settings.top_k or RETRIEVAL_TOP_K))
    web_limit = max(1, int(max_web_results or settings.search_max_results or WEB_SEARCH_MAX_RESULTS))

    # 1. Retrieve -----------------------------------------------------------
    yield ("status", "Embedding your question and searching indexed sources…")
    documents, diagnostics = retrieval.retrieve(
        engine, workspace, original_question, settings, top_k=limit
    )
    warnings.extend(diagnostics.get("warnings") or [])
    retrieve_entry = {
        "node": "retrieve",
        "title": "Retrieval",
        "documents": documents,
        "top_k": limit,
        "chunks_searched": diagnostics.get("chunks_searched", 0),
        "best_score": diagnostics.get("best_score", 0.0),
        "embedding_model": settings.effective_model("embed"),
        "embedding_provider": settings.provider_label("embed"),
    }
    trace.append(retrieve_entry)
    yield ("step", retrieve_entry)

    # 2. Grade relevance ----------------------------------------------------
    kept: list[dict[str, Any]] = []
    graded: list[dict[str, Any]] = []
    for index, document in enumerate(documents):
        yield ("status", f"Grading passage {index + 1} of {len(documents)} for relevance…")
        decision: bool | None = None
        error_message: str | None = None
        try:
            raw = providers.complete_chat(
                settings,
                [
                    {
                        "role": "user",
                        "content": (
                            f"Document passage:\n\n{str(document.get('text') or '')[:6000]}\n\n"
                            f"Question: {original_question}"
                        ),
                    }
                ],
                system=GRADE_SYSTEM_PROMPT,
                max_tokens=128,
            )
            decision = parse_grade(raw)
            if decision is None:
                error_message = "unclear grading response"
        except Exception as exc:  # noqa: BLE001
            error_message = str(exc)

        record = {
            "title": document.get("title") or "Source",
            "source": document.get("source") or "",
            "snippet": str(document.get("text") or "")[:900],
            "kind": document.get("kind") or "",
            "page": document.get("page"),
        }
        if decision is False:
            record["decision"] = "no"
        elif decision is True:
            record["decision"] = "yes"
            kept.append(document)
        else:
            record["decision"] = "error"
            record["error"] = error_message or "unclear grading response"
            kept.append(document)
            warnings.append(
                "Relevance grading failed for one passage; kept it to be safe. "
                f"({record['error']})"
            )
        graded.append(record)

    weak = len(kept) == 0
    grade_entry = {
        "node": "grade_documents",
        "title": "Relevance grading",
        "documents": kept,
        "graded": graded,
        "total": len(documents),
        "kept": len(kept),
        "filtered": len(documents) - len(kept),
        "weak": weak,
    }
    trace.append(grade_entry)
    yield ("step", grade_entry)

    # 3. Recover: rewrite query + web search --------------------------------
    rewritten_query = original_question
    web_documents: list[dict[str, Any]] = []
    search_error: str | None = None
    search_label = settings.provider_label("search")

    if weak:
        yield ("status", "Evidence is weak. Rewriting the question for a better search…")
        try:
            raw_rewrite = providers.complete_chat(
                settings,
                [{"role": "user", "content": original_question}],
                system=REWRITE_SYSTEM_PROMPT,
                max_tokens=128,
            )
            lines = [line.strip() for line in str(raw_rewrite or "").splitlines() if line.strip()]
            rewritten = " ".join((lines[0] if lines else "").split()).strip("\"' ")
            if rewritten:
                rewritten_query = rewritten[:500]
            else:
                warnings.append("Query rewrite returned an empty question; used the original.")
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"Query rewrite failed: {exc}. Used the original question.")
        rewrite_entry = {
            "node": "transform_query",
            "title": "Query rewrite",
            "original": original_question,
            "rewritten": rewritten_query,
        }
        trace.append(rewrite_entry)
        yield ("step", rewrite_entry)

        if settings.provider_id("search") != "off":
            yield ("status", f"Searching the web with {search_label}…")
            try:
                web_documents = providers.web_search(
                    settings, rewritten_query, max_results=web_limit
                )
                if not web_documents:
                    search_error = f"{search_label} returned no web results."
                    warnings.append(search_error)
            except Exception as exc:  # noqa: BLE001
                search_error = str(exc)
                warnings.append(f"Web search failed: {exc}")
                web_documents = []
        else:
            search_error = "Web search is turned off in Settings."
            warnings.append("Web search is turned off; answered from the best available local evidence.")
        web_entry = {
            "node": "web_search",
            "title": "Web search",
            "provider": search_label,
            "query": rewritten_query,
            "documents": web_documents,
            "error": search_error,
        }
        trace.append(web_entry)
        yield ("step", web_entry)

    # 4. Choose evidence and generate ---------------------------------------
    if kept:
        context_documents = kept
        mode = "local"
    elif web_documents:
        context_documents = web_documents
        mode = "web"
    elif documents:
        context_documents = documents
        mode = "local_weak"
    else:
        context_documents = []
        mode = "general"

    generate_entry = {
        "node": "generate",
        "title": "Answer synthesis",
        "model": settings.effective_model("llm"),
        "provider": settings.provider_label("llm"),
        "documents": len(context_documents),
        "mode": mode,
    }
    trace.append(generate_entry)
    yield ("step", generate_entry)
    yield ("status", "Writing the answer…")

    messages, system_prompt = build_generation_messages(original_question, context_documents)
    answer_parts: list[str] = []
    try:
        for token in providers.stream_chat(
            settings, messages, system=system_prompt, max_tokens=1800
        ):
            answer_parts.append(token)
            yield ("token", token)
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"Answer generation failed: {exc}")
        if not "".join(answer_parts).strip():
            fallback_text = f"I could not generate an answer: {exc}"
            answer_parts.append(fallback_text)
            yield ("token", fallback_text)

    answer = "".join(answer_parts).strip() or "The model returned an empty answer."
    final = {
        "answer": answer,
        "sources": collect_sources(context_documents),
        "trace": trace,
        "mode": mode,
        "warnings": warnings,
        "original_question": original_question,
        "rewritten_query": rewritten_query,
        "provider": settings.provider_label("llm"),
        "model": settings.effective_model("llm"),
        "search_provider": search_label,
    }
    yield ("final", final)

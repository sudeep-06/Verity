"""Provider-agnostic clients for chat, embeddings and web search."""

from __future__ import annotations

import time
from typing import Any, Iterator
from urllib.parse import parse_qs, unquote, urlparse

import requests
from bs4 import BeautifulSoup

from .embeddings import local_embed
from .settings import Settings


class ProviderError(RuntimeError):
    """A provider call failed; the message is safe to show to the user."""


def _short_error(exc: Exception, limit: int = 400) -> str:
    message = " ".join(str(exc).split())
    return message[:limit] + ("…" if len(message) > limit else "")


def _require_base_url(base_url: str, label: str) -> str:
    url = (base_url or "").strip()
    if not url:
        raise ProviderError(f"Add a base URL for {label} in Settings.")
    return url


def _http_error_message(label: str, response: requests.Response) -> str:
    detail = ""
    try:
        body = response.json()
        if isinstance(body, dict):
            error = body.get("error")
            if isinstance(error, dict):
                detail = str(error.get("message") or error.get("code") or "")
            elif error:
                detail = str(error)
            if not detail:
                detail = str(body.get("detail") or body.get("message") or "")
    except Exception:  # noqa: BLE001
        detail = (response.text or "")[:250]
    message = f"{label} request failed (HTTP {response.status_code})"
    if detail:
        message += f": {_short_error(Exception(detail))}"
    if response.status_code == 429:
        message += " The provider is rate-limiting requests. Wait a moment or check your plan."
    return message


def _post_json(
    label: str, url: str, headers: dict[str, str], payload: dict[str, Any], timeout: int = 120
) -> dict[str, Any]:
    """POST JSON with one retry on rate-limit or server errors."""
    last_message = ""
    for attempt in range(2):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=timeout)
        except requests.RequestException as exc:
            last_message = f"Could not reach {label}: {_short_error(exc)}"
            if attempt == 0:
                time.sleep(1.0)
                continue
            raise ProviderError(last_message) from exc
        if response.status_code == 429 or response.status_code >= 500:
            last_message = _http_error_message(label, response)
            if attempt == 0:
                time.sleep(1.0)
                continue
            raise ProviderError(last_message)
        if response.status_code >= 400:
            raise ProviderError(_http_error_message(label, response))
        try:
            body = response.json()
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(f"{label} returned invalid JSON.") from exc
        if not isinstance(body, dict):
            raise ProviderError(f"{label} returned an unexpected response.")
        return body
    raise ProviderError(last_message or f"{label} request failed.")


# ---------------------------------------------------------------------------
# Chat / answer generation
# ---------------------------------------------------------------------------


def _clean_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Keep valid user/assistant turns and merge consecutive same-role turns."""
    cleaned: list[dict[str, str]] = []
    for message in messages:
        role = message.get("role")
        content = str(message.get("content") or "").strip()
        if role not in ("user", "assistant") or not content:
            continue
        if cleaned and cleaned[-1]["role"] == role:
            cleaned[-1]["content"] = f"{cleaned[-1]['content']}\n\n{content}"
        else:
            cleaned.append({"role": role, "content": content})
    while cleaned and cleaned[0]["role"] != "user":
        cleaned.pop(0)
    return cleaned


def _stream_anthropic(
    api_key: str, model: str, messages: list[dict[str, str]], system: str | None, max_tokens: int
) -> Iterator[str]:
    if not api_key:
        raise ProviderError("Add an API key for Anthropic (Claude) in Settings.")
    try:
        import anthropic
    except ImportError as exc:  # pragma: no cover - dependency is in requirements
        raise ProviderError("The anthropic package is not installed.") from exc

    clean = _clean_messages(messages)
    if not clean:
        raise ProviderError("No message to send.")
    kwargs: dict[str, Any] = {"model": model, "max_tokens": max_tokens, "messages": clean}
    if system:
        kwargs["system"] = system
    try:
        client = anthropic.Anthropic(api_key=api_key, timeout=120.0)
        with client.messages.stream(**kwargs) as stream:
            for text in stream.text_stream:
                if text:
                    yield text
    except ProviderError:
        raise
    except Exception as exc:  # noqa: BLE001 - SDK raises many error types
        raise ProviderError(f"Anthropic request failed: {_short_error(exc)}") from exc


def _stream_openai_compatible(
    provider_id: str,
    label: str,
    api_key: str,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    system: str | None,
    max_tokens: int,
) -> Iterator[str]:
    base_url = _require_base_url(base_url, label)
    try:
        from openai import OpenAI
    except ImportError as exc:  # pragma: no cover
        raise ProviderError("The openai package is not installed.") from exc

    client_kwargs: dict[str, Any] = {
        "api_key": api_key or "not-needed",
        "base_url": base_url,
        "timeout": 120.0,
        "max_retries": 1,
    }
    if provider_id == "openrouter":
        client_kwargs["default_headers"] = {
            "HTTP-Referer": "https://github.com/sudeep-06/Verity-Corrective_RAG",
            "X-Title": "Verity Corrective RAG",
        }
    client = OpenAI(**client_kwargs)

    payload_messages: list[dict[str, str]] = []
    if system:
        payload_messages.append({"role": "system", "content": system})
    payload_messages.extend(_clean_messages(messages))

    try:
        stream = client.chat.completions.create(
            model=model, messages=payload_messages, stream=True
        )
        for event in stream:
            choices = getattr(event, "choices", None) or []
            if not choices:
                continue
            delta = getattr(choices[0], "delta", None)
            content = getattr(delta, "content", None)
            if content:
                yield content
    except ProviderError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ProviderError(f"{label} request failed: {_short_error(exc)}") from exc


def stream_chat(
    settings: Settings,
    messages: list[dict[str, Any]],
    system: str | None = None,
    max_tokens: int = 2048,
) -> Iterator[str]:
    """Stream a chat completion from the configured answer provider."""
    provider = settings.provider_id("llm")
    preset = settings.provider_preset("llm")
    label = str(preset.get("label", provider))
    model = settings.effective_model("llm")
    if not model:
        raise ProviderError(f"Choose a model for {label} in Settings.")
    api_key = settings.effective_key("llm")
    if preset.get("requires_key") and not api_key:
        raise ProviderError(f"Add an API key for {label} in Settings.")

    if preset.get("compat") == "anthropic":
        yield from _stream_anthropic(api_key, model, messages, system, max_tokens)
        return
    yield from _stream_openai_compatible(
        provider,
        label,
        api_key,
        settings.effective_base_url("llm"),
        model,
        messages,
        system,
        max_tokens,
    )


def complete_chat(
    settings: Settings,
    messages: list[dict[str, Any]],
    system: str | None = None,
    max_tokens: int = 2048,
) -> str:
    return "".join(stream_chat(settings, messages, system=system, max_tokens=max_tokens))


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------


def _embed_openai_compatible(
    provider_id: str,
    label: str,
    api_key: str,
    base_url: str,
    model: str,
    texts: list[str],
    batch_size: int = 32,
    max_retries: int = 1,
) -> list[list[float]]:
    from openai import OpenAI

    client_kwargs: dict[str, Any] = {
        "api_key": api_key or "not-needed",
        "base_url": base_url,
        "timeout": 120.0,
        "max_retries": max_retries,
    }
    if provider_id == "openrouter":
        client_kwargs["default_headers"] = {
            "HTTP-Referer": "https://github.com/sudeep-06/Verity-Corrective_RAG",
            "X-Title": "Verity Corrective RAG",
        }
    client = OpenAI(**client_kwargs)
    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = [text if text.strip() else " " for text in texts[start : start + batch_size]]
        try:
            response = client.embeddings.create(model=model, input=batch)
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(f"{label} embedding request failed: {_short_error(exc)}") from exc
        data = list(getattr(response, "data", None) or [])
        data.sort(key=lambda item: getattr(item, "index", 0))
        batch_vectors = [list(map(float, item.embedding)) for item in data]
        if len(batch_vectors) != len(batch):
            raise ProviderError(
                f"{label} returned {len(batch_vectors)} embeddings for {len(batch)} inputs."
            )
        vectors.extend(batch_vectors)
    return vectors


def embed_texts(settings: Settings, texts: list[str]) -> list[list[float]]:
    """Embed a list of strings with the configured embedding provider."""
    if not texts:
        return []
    provider_id = settings.provider_id("embed")
    preset = settings.provider_preset("embed")
    label = str(preset.get("label", provider_id))
    if preset.get("compat") == "local":
        return local_embed(texts)

    model = settings.effective_model("embed")
    if not model:
        raise ProviderError(f"Choose an embedding model for {label} in Settings.")
    api_key = settings.effective_key("embed")
    if preset.get("requires_key") and not api_key:
        raise ProviderError(f"Add an API key for {label} embeddings in Settings.")
    base_url = _require_base_url(settings.effective_base_url("embed"), label)

    try:
        import openai  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise ProviderError("The openai package is not installed.") from exc

    # Gemini Embedding 2 aggregates a batch into one embedding, so send one
    # input per request. gemini-embedding-001 supports batches.
    sequential = provider_id == "google" and "embedding-2" in model
    return _embed_openai_compatible(
        provider_id,
        label,
        api_key,
        base_url,
        model,
        texts,
        batch_size=1 if sequential else 32,
    )


# ---------------------------------------------------------------------------
# Web search providers (corrective fallback)
# ---------------------------------------------------------------------------


def _web_doc(title: str, url: str, content: str, provider_label: str) -> dict[str, Any]:
    title = " ".join(str(title or "").split()) or str(url or "Web result")
    content = str(content or "").strip()
    return {
        "title": title[:300],
        "source": str(url or "").strip(),
        "text": (content or title)[:6000],
        "kind": "web",
        "provider": provider_label,
    }


def _search_openrouter(settings: Settings, query: str, max_results: int) -> list[dict[str, Any]]:
    preset = settings.provider_preset("search")
    label = str(preset.get("label", "OpenRouter Web Search"))
    api_key = settings.effective_key("search")
    if not api_key:
        raise ProviderError(f"Add an API key for {label} in Settings.")
    model = settings.effective_model("search")
    if not model:
        raise ProviderError(f"Choose a model for {label} in Settings.")
    base_url = _require_base_url(settings.effective_search_base_url(), label)
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/sudeep-06/Verity-Corrective_RAG",
        "X-Title": "Verity Corrective RAG",
    }
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a web research assistant. Use the provided web search results "
                    "to answer the query concisely."
                ),
            },
            {"role": "user", "content": query},
        ],
        "plugins": [{"id": "web", "max_results": max_results}],
        "max_tokens": 700,
    }
    body = _post_json(label, f"{base_url.rstrip('/')}/chat/completions", headers, payload, timeout=180)
    if body.get("error"):
        raise ProviderError(f"{label} failed: {_short_error(Exception(str(body['error'])))}")
    choices = body.get("choices") or []
    if not choices:
        raise ProviderError(f"{label} returned no choices.")
    message = choices[0].get("message") or {}
    annotations = message.get("annotations") or []

    documents: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    for annotation in annotations:
        if not isinstance(annotation, dict):
            continue
        citation = annotation.get("url_citation")
        if not isinstance(citation, dict):
            citation = {}
        url = str(citation.get("url") or annotation.get("url") or "").strip()
        title = str(citation.get("title") or annotation.get("title") or url or "Web result").strip()
        content = str(
            citation.get("content") or annotation.get("content") or annotation.get("text") or ""
        ).strip()
        if not url and not content:
            continue
        if url and url in seen_urls:
            continue
        if url:
            seen_urls.add(url)
        documents.append(_web_doc(title, url or "openrouter_web_search", content, label))
        if len(documents) >= max_results:
            break
    if not documents and str(message.get("content") or "").strip():
        documents.append(
            _web_doc(
                "OpenRouter web search answer",
                "openrouter_web_search",
                str(message["content"]).strip(),
                label,
            )
        )
    return documents


def _search_tavily(settings: Settings, query: str, max_results: int) -> list[dict[str, Any]]:
    label = "Tavily"
    api_key = settings.effective_key("search")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    else:
        headers["X-Tavily-Access-Mode"] = "keyless"
    payload = {"query": query, "max_results": max_results, "search_depth": "basic"}
    body = _post_json(label, "https://api.tavily.com/search", headers, payload, timeout=60)
    results = body.get("results")
    if not isinstance(results, list):
        raise ProviderError(f"{label} returned no results.")
    documents: list[dict[str, Any]] = []
    for item in results:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        title = str(item.get("title") or url or "Web result")
        content = str(item.get("content") or item.get("snippet") or "")
        if not url and not content:
            continue
        documents.append(_web_doc(title, url, content, label))
        if len(documents) >= max_results:
            break
    return documents


def _resolve_ddg_url(href: str) -> str:
    href = str(href or "").strip()
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    try:
        parsed = urlparse(href)
    except Exception:  # noqa: BLE001
        return href
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        values = parse_qs(parsed.query).get("uddg")
        if values:
            return unquote(values[0])
    return href


def _parse_ddg_html(markup: str, max_results: int) -> list[dict[str, Any]]:
    soup = BeautifulSoup(markup or "", "html.parser")
    documents: list[dict[str, Any]] = []

    # DuckDuckGo Lite layout.
    links = soup.select("a.result-link")
    snippets = soup.select("td.result-snippet, .result-snippet")
    for index, link in enumerate(links):
        title = link.get_text(" ", strip=True)
        url = _resolve_ddg_url(str(link.get("href") or ""))
        snippet = snippets[index].get_text(" ", strip=True) if index < len(snippets) else ""
        if not title and not url:
            continue
        documents.append(_web_doc(title, url, snippet or title, "DuckDuckGo"))
        if len(documents) >= max_results:
            return documents

    # DuckDuckGo HTML layout.
    for block in soup.select("div.result, div.web-result"):
        link = block.select_one("a.result__a") or block.select_one("a.result__url")
        if link is None:
            continue
        title = link.get_text(" ", strip=True)
        url = _resolve_ddg_url(str(link.get("href") or ""))
        snippet_el = block.select_one(".result__snippet")
        snippet = snippet_el.get_text(" ", strip=True) if snippet_el is not None else ""
        if not title and not url:
            continue
        documents.append(_web_doc(title, url, snippet or title, "DuckDuckGo"))
        if len(documents) >= max_results:
            break
    return documents


def _search_duckduckgo(query: str, max_results: int) -> list[dict[str, Any]]:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml",
        "Accept-Language": "en-US,en;q=0.9",
    }
    last_error = ""
    for url in ("https://lite.duckduckgo.com/lite/", "https://html.duckduckgo.com/html/"):
        try:
            response = requests.get(url, params={"q": query}, headers=headers, timeout=25)
        except requests.RequestException as exc:
            last_error = f"Could not reach DuckDuckGo: {_short_error(exc)}"
            continue
        if response.status_code >= 400:
            last_error = f"DuckDuckGo returned HTTP {response.status_code}."
            continue
        documents = _parse_ddg_html(response.text or "", max_results)
        if documents:
            return documents
        last_error = "DuckDuckGo returned no results (it may be rate-limiting automated requests)."
    raise ProviderError(
        f"{last_error} Try Tavily or OpenRouter web search in Settings for reliable fallback."
    )


def web_search(settings: Settings, query: str, max_results: int = 3) -> list[dict[str, Any]]:
    """Run web search with the configured search provider."""
    query = (query or "").strip()
    if not query:
        return []
    provider_id = settings.provider_id("search")
    if provider_id == "off":
        return []
    if provider_id == "openrouter":
        return _search_openrouter(settings, query, max_results)
    if provider_id == "tavily":
        return _search_tavily(settings, query, max_results)
    if provider_id == "duckduckgo":
        return _search_duckduckgo(query, max_results)
    raise ProviderError(f"Unsupported web search provider: {provider_id}")


# ---------------------------------------------------------------------------
# Model discovery
# ---------------------------------------------------------------------------


def _response_json(response: requests.Response) -> dict[str, Any]:
    if response.status_code >= 400:
        detail = ""
        try:
            body = response.json()
            if isinstance(body.get("error"), dict):
                detail = body["error"].get("message", "")
            else:
                detail = body.get("error") or body.get("detail") or body.get("message") or ""
        except Exception:  # noqa: BLE001
            detail = (response.text or "")[:200]
        raise ProviderError(
            f"Model list request failed (HTTP {response.status_code}): {detail or response.reason}"
        )
    try:
        data = response.json()
    except Exception as exc:  # noqa: BLE001
        raise ProviderError("Provider returned invalid JSON for the model list.") from exc
    return data if isinstance(data, dict) else {}


def fetch_models(settings: Settings, role: str) -> list[str]:
    """Fetch available model ids for a role ("llm", "embed" or "search")."""
    provider_id = settings.provider_id(role)
    preset = settings.provider_preset(role)
    presets_list = [str(m) for m in preset.get("models", [])]
    label = str(preset.get("label", provider_id))

    if not preset.get("requires_model", True) or provider_id in ("local", "off", "tavily", "duckduckgo"):
        return presets_list

    api_key = settings.effective_key(role)
    if preset.get("requires_key") and not api_key:
        raise ProviderError(f"Add an API key for {label} first.")

    if role == "llm" and preset.get("compat") == "anthropic":
        try:
            import anthropic

            client = anthropic.Anthropic(api_key=api_key, timeout=30.0)
            page = client.models.list(limit=100)
            models = [str(item.id) for item in page.data if getattr(item, "id", None)]
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(f"Anthropic model list failed: {_short_error(exc)}") from exc
        return models or presets_list

    base_url = settings.effective_base_url(role)
    if not base_url:
        raise ProviderError(f"Add a base URL for {label} first.")
    url = base_url.rstrip("/") + "/models"
    if provider_id == "openrouter" and role == "embed":
        url = base_url.rstrip("/") + "/embeddings/models"
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        response = requests.get(url, headers=headers, timeout=20)
    except requests.RequestException as exc:
        raise ProviderError(f"Could not reach {label}: {_short_error(exc)}") from exc
    body = _response_json(response)

    raw_models: list[str] = []
    for key in ("data", "models"):
        entries = body.get(key)
        if isinstance(entries, list):
            for entry in entries:
                if isinstance(entry, dict):
                    name = entry.get("id") or entry.get("name") or entry.get("model")
                    if name:
                        raw_models.append(str(name))
                elif isinstance(entry, str):
                    raw_models.append(entry)
            if raw_models:
                break

    if provider_id == "google":
        raw_models = [
            name.split("/", 1)[1] if name.startswith("models/") else name
            for name in raw_models
        ]
    models = sorted({name for name in raw_models if name})

    if role == "embed" and provider_id != "openrouter":
        filtered = [name for name in models if "embed" in name.lower()]
        if filtered:
            models = filtered
    elif role in ("llm", "search"):
        excluded = (
            "embed",
            "whisper",
            "tts",
            "audio",
            "speech",
            "transcribe",
            "realtime",
            "image",
            "dall-e",
            "moderation",
            "guard",
        )
        filtered = [name for name in models if not any(word in name.lower() for word in excluded)]
        if filtered:
            models = filtered

    return models[:500] or presets_list

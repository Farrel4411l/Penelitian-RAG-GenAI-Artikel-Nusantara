"""Shared helpers for the isolated research evaluation suite."""
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from src.agents.llm_factory import _build_raw_llm

load_dotenv()


def extract_text_content(content: Any) -> str:
    """Normalizes string or list-of-blocks LLM message content to plain text."""
    if content is None:
        return ""
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts).strip()
    return str(content).strip()


def extract_total_tokens(response: Any) -> int:
    """Extracts total_tokens across LangChain providers (Gemini, Groq, Cohere, OpenAI)."""
    if hasattr(response, "usage_metadata") and response.usage_metadata:
        val = response.usage_metadata.get("total_tokens")
        if val:
            return int(val)
    if hasattr(response, "response_metadata") and response.response_metadata:
        meta = response.response_metadata
        if "token_usage" in meta and isinstance(meta["token_usage"], dict):
            return int(meta["token_usage"].get("total_tokens", 0))
        if "meta" in meta and isinstance(meta["meta"], dict):
            billed = meta["meta"].get("billed_units") or meta["meta"].get("tokens") or {}
            if isinstance(billed, dict):
                return int(billed.get("input_tokens", 0)) + int(billed.get("output_tokens", 0))
    return 0


def build_strict_llm(
    model_identifier: str,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    thinking_budget: Optional[int] = None,
    timeout: int = 90,
):
    """
    Instantiates an exact raw ChatModel WITHOUT cross-provider failover,
    ensuring experimental reproducibility for academic benchmarking.
    Supports `openai/<model>` in addition to `gemini/`, `groq/`, `cohere/`, `openrouter/`.
    """
    if "/" in model_identifier:
        provider, model_name = model_identifier.split("/", 1)
    else:
        provider, model_name = "gemini", model_identifier

    prov = provider.lower()
    if prov == "openai":
        kwargs: Dict[str, Any] = {
            "model": model_name,
            "api_key": os.getenv("OPENAI_API_KEY"),
            "timeout": timeout,
        }
        if model_name.startswith("gpt-4"):
            kwargs["temperature"] = 0.0 if temperature is None else temperature
        if max_tokens is not None:
            kwargs["max_completion_tokens"] = max_tokens
        return ChatOpenAI(**kwargs)

    if prov == "openrouter":
        or_key = os.getenv("OPENROUTER_RESEARCH_API_KEY") or os.getenv("OPENROUTER_API_KEY")
        kwargs_or: Dict[str, Any] = {
            "model": model_name,
            "temperature": 0.0 if temperature is None else temperature,
            "api_key": or_key,
            "base_url": "https://openrouter.ai/api/v1",
            "timeout": timeout,
            "max_tokens": max_tokens if max_tokens is not None else 4096,
        }
        m_low = model_name.lower()
        if "qwen3.8" in m_low or "qwen3.7" in m_low:
            kwargs_or["extra_body"] = {"reasoning": {"enabled": False}}
        elif "gpt-oss" in m_low:
            kwargs_or["extra_body"] = {"reasoning": {"effort": "low"}}
        return ChatOpenAI(**kwargs_or)

    if prov == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        kwargs_gm: Dict[str, Any] = {
            "model": model_name,
            "temperature": 0.7 if temperature is None else temperature,
            "api_key": os.getenv("GEMINI_API_KEY"),
            "timeout": timeout,
            "request_timeout": timeout,
        }
        if max_tokens is not None:
            kwargs_gm["max_output_tokens"] = max_tokens
        if thinking_budget is not None and "3.5-flash-lite" not in model_name:
            kwargs_gm["thinking_budget"] = thinking_budget
        return ChatGoogleGenerativeAI(**kwargs_gm)

    llm = _build_raw_llm(model_identifier, temperature=temperature, max_tokens=max_tokens)
    for attr in ("timeout", "request_timeout"):
        if hasattr(llm, attr):
            try:
                setattr(llm, attr, timeout)
            except Exception:
                pass
    return llm


def install_isolated_pgvector_nullpool() -> None:
    """
    Applies in-memory NullPool patch to `src.retriever.search.get_vectorstore`
    during research runs without editing `src/retriever/search.py`.
    """
    try:
        from sqlalchemy.pool import NullPool
        from langchain_community.vectorstores import PGVector
        import src.retriever.search as search_mod

        if getattr(search_mod, "_research_nullpool_installed", False):
            return

        _shared_store = {"instance": None}

        def _research_get_vectorstore():
            if _shared_store["instance"] is not None:
                return _shared_store["instance"]
            if not search_mod.DATABASE_URL:
                raise ValueError("DATABASE_URL tidak disetel di .env")
            _shared_store["instance"] = PGVector(
                collection_name=search_mod.COLLECTION_NAME,
                connection_string=search_mod.DATABASE_URL,
                embedding_function=search_mod.get_embeddings(),
                engine_args={"poolclass": NullPool},
                create_extension=False,
            )
            return _shared_store["instance"]

        search_mod.get_vectorstore = _research_get_vectorstore
        search_mod._research_nullpool_installed = True
    except Exception as exc:
        print(f"[Research Eval] Info NullPool patch dilewati: {exc}")


def strip_think_tags(text: str) -> str:
    """Removes reasoning `<think>...</think>` blocks if leaked by reasoning models."""
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL | re.IGNORECASE).strip()


def is_refusal_response(text: str) -> bool:
    """Detects whether the generated output states insufficient context rather than fabricating."""
    low = (text or "").lower()[:600]
    markers = (
        "tidak terdapat informasi",
        "tidak ada informasi",
        "konteks tidak menyediakan",
        "tidak ada di database",
        "tidak memiliki informasi",
        "mohon maaf, saya tidak",
    )
    return any(m in low for m in markers)


def invoke_with_backoff(llm: Any, messages: List[Any], max_retries: int = 5, call_timeout_s: int = 100) -> Any:
    """Retries transient 429/503/timeout rate limits WITHOUT switching models."""
    import concurrent.futures

    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            fut = executor.submit(llm.invoke, messages)
            try:
                res = fut.result(timeout=call_timeout_s)
                executor.shutdown(wait=False)
                return res
            except concurrent.futures.TimeoutError:
                executor.shutdown(wait=False)
                raise TimeoutError(f"LLM call exceeded {call_timeout_s}s watchdog timeout")
        except Exception as exc:
            last_err = exc
            low = str(exc).lower()
            is_rate = any(k in low for k in (
                "429", "502", "503", "504", "rate limit", "rate_limit",
                "resource_exhausted", "otpm", "timeout", "timed out",
                "connecterror", "connection", "10054", "reset by peer",
            ))
            if is_rate and attempt < max_retries - 1:
                wait_s = min(60, 15 * (attempt + 1))
                print(f"   [Retry {attempt + 1}/{max_retries}] {type(exc).__name__}: {str(exc)[:100]} -> menunggu {wait_s}s...", flush=True)
                time.sleep(wait_s)
                continue
            raise
    if last_err:
        raise last_err

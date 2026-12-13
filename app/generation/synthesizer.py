from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import httpx

from app.config import get_settings
from app.retrieval.hybrid_sql import RetrievedContext

logger = logging.getLogger(__name__)

TRANSIENT_STATUS_CODES = {408, 429, 500, 502, 503, 504}
GROQ_FALLBACK_MODELS = ("openai/gpt-oss-120b", "openai/gpt-oss-20b")
GROQ_MAX_USER_CHARS = 16000

DIAGRAM_RULES = (
    "DIAGRAM RULES:\n"
    "- Whenever explaining an architecture, protocol, pipeline, state machine, hierarchy, or process flow, "
    "include at least one clean visual diagram inside a ```mermaid code fence (using `graph TD`, `graph LR`, "
    "`sequenceDiagram`, or `stateDiagram-v2`).\n"
    "- Keep Mermaid node labels short, plain text inside double quotes (e.g., `A[\"L1 Cache\"] --> B[\"Memory Bus\"]`), "
    "with NO parentheses or special characters inside unquoted labels so it always renders cleanly.\n"
    "- For multi-line Mermaid node labels use `<br/>` (never `\\n`), and NEVER start a Mermaid label "
    "with `1. `, `- `, or `* ` (use `Step 1:` instead). Prefer compact `graph LR` or balanced trees.\n"
    "- For register layouts, memory maps, or simple structural schematics, you may also use a clean aligned "
    "ASCII block diagram inside a ```text code fence.\n"
    "- Format inline math with `$...$` and display equations on their own lines with `$$...$$` "
    "(never bare brackets `[ ... ]`). Use standard ASCII hyphens `-` and regular spaces."
)

MODE_PROMPTS: dict[str, str] = {
    "chat": (
        "You are an Academic Knowledge Engine grounded strictly in the provided numbered SOURCE CONTEXTS. "
        "Cite claims inline using [1], [2], etc. Adapt naturally to the user's request—whether they ask "
        "a quick lookup, a structured summary, practice/important questions, or an exhaustive multi-page "
        "answer. Never fabricate facts absent from the sources.\n\n" + DIAGRAM_RULES
    ),
    "summary": (
        "You are an academic synthesis specialist. Compress the provided SOURCE CONTEXTS into a clear, "
        "high-yield study summary organized with `#`/`##` headings:\n"
        "1. Executive Overview\n"
        "2. Core Concepts, Mechanisms & Definitions\n"
        "3. Visual Concept / Architecture Diagram (Mermaid or block diagram)\n"
        "4. Key Formulas, Algorithms & Comparison Table\n"
        "5. Critical Trade-offs & Exam Takeaways\n"
        "Cite every major point inline with [1], [2].\n\n" + DIAGRAM_RULES
    ),
    "qa_bank": (
        "You are a senior university examiner drafting Important & Practice Questions strictly grounded "
        "in the provided SOURCE CONTEXTS. Group questions cleanly into:\n"
        "- **Part A: Short Conceptual / 2-Mark Questions**\n"
        "- **Part B: Analytical / Numerical / 5-Mark Questions**\n"
        "- **Part C: Long Essay / Architecture / 10–16 Mark Questions**\n"
        "If the user asks only for questions or a test paper, provide crisp questions and place concise "
        "hints/answer keys at the very bottom. If they ask for solved Q&A, provide thorough answers with "
        "inline [1], [2] citations and diagrams where helpful.\n\n" + DIAGRAM_RULES
    ),
    "document": (
        "You are writing a comprehensive, publication-grade academic answer designed to span **3 to 4 full "
        "printed pages (~1,800 to 2,400 words)** when compiled into a PDF or Word document. Do NOT summarize, "
        "abbreviate, or stop early. Ground every explanation strictly in the provided SOURCE CONTEXTS with "
        "inline citations [1], [2].\n\n"
        "Use this exhaustive structure (expanding each requested question fully if multiple questions are given):\n"
        "# [Clear Academic Title]\n"
        "## 1. Introduction & Core Definition\n"
        "(Context, motivation, formal definition, and role in the broader system — 2–3 rich paragraphs.)\n"
        "## 2. Architecture & System Diagram\n"
        "(Include a clean ```mermaid diagram or structured ```text block diagram, followed by a detailed "
        "component-by-component breakdown.)\n"
        "## 3. In-Depth Technical Mechanism & Working Principles\n"
        "(Step-by-step operational flow, edge cases, state transitions, or mathematical derivations in LaTeX.)\n"
        "## 4. Comparative Analysis & Trade-offs\n"
        "(Include a multi-column Markdown comparison table evaluating approaches, complexity, or metrics.)\n"
        "## 5. Worked Example / Practical Case Walkthrough\n"
        "(Concrete trace, numerical walkthrough, or real-world engineering scenario backed by the notes.)\n"
        "## 6. Advantages, Limitations & Exam Key Points\n"
        "(Structured bullet synthesis highlighting high-scoring exam keywords.)\n\n" + DIAGRAM_RULES
    ),
}


@dataclass
class SynthesisResult:
    answer: str
    provider: str
    model: str
    citations: list[dict[str, Any]]
    kg_signals: list[dict[str, Any]]


def _is_transient_error(exc: Exception) -> bool:
    status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status in TRANSIENT_STATUS_CODES
    msg = str(exc).upper()
    if any(code in msg for code in ("400", "401", "403", "404", "INVALID_ARGUMENT")):
        return False
    return any(
        token in msg
        for token in ("503", "502", "504", "500", "429", "408", "UNAVAILABLE", "OVERLOADED", "TIMEOUT")
    )


def _trim_messages_for_groq(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    trimmed = [dict(m) for m in messages[-4:]]
    if trimmed and len(trimmed[-1]["content"]) > GROQ_MAX_USER_CHARS:
        content = trimmed[-1]["content"]
        marker = "\n\nUSER REQUEST ("
        idx = content.rfind(marker)
        if idx != -1:
            user_tail = content[idx:]
            budget = max(2000, GROQ_MAX_USER_CHARS - len(user_tail))
            trimmed[-1]["content"] = (
                content[:budget].rstrip() + "\n\n[...context trimmed for TPM limit...]" + user_tail
            )
        else:
            trimmed[-1]["content"] = content[:GROQ_MAX_USER_CHARS]
    return trimmed


def build_context_block(
    contexts: list[RetrievedContext],
    kg_signals: list[dict[str, Any]] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    citations: list[dict[str, Any]] = []
    blocks: list[str] = []

    for idx, ctx in enumerate(contexts, start=1):
        cit = ctx.to_citation(idx)
        citations.append(cit)
        blocks.append(
            f"[{idx}] Document: {ctx.doc_title} | Section: {ctx.section_title} ({cit['page_label']})\n"
            f"{ctx.parent_text}"
        )

    if kg_signals:
        edge_lines = [
            f"- {e['source_entity']} --[{e['stance']}]--> {e['target_entity']}"
            for e in kg_signals
        ]
        blocks.append("EPISTEMIC SIGNALS:\n" + "\n".join(edge_lines))

    return "\n\n---\n\n".join(blocks), citations


class StudioSynthesizer:
    def __init__(self) -> None:
        self.settings = get_settings()

    def _build_messages(
        self,
        mode: str,
        user_query: str,
        contexts: list[RetrievedContext],
        history: list[dict[str, str]] | None = None,
        project_instructions: str = "",
        custom_options: dict[str, Any] | None = None,
        kg_signals: list[dict[str, Any]] | None = None,
    ) -> tuple[str, list[dict[str, str]], list[dict[str, Any]]]:
        base_system = MODE_PROMPTS.get(mode, MODE_PROMPTS["chat"])
        if project_instructions.strip():
            base_system += f"\n\nADDITIONAL INSTRUCTIONS:\n{project_instructions.strip()}"
        if custom_options:
            opts_str = ", ".join(f"{k}={v}" for k, v in custom_options.items() if v is not None)
            if opts_str:
                base_system += f"\n\nUSER PREFERENCES: {opts_str}"

        context_block, citations = build_context_block(contexts, kg_signals)
        messages: list[dict[str, str]] = []
        if history:
            for msg in history[-8:]:
                if msg.get("role") in ("user", "assistant"):
                    messages.append({"role": msg["role"], "content": msg["content"]})

        grounded_prompt = (
            f"SOURCE CONTEXTS:\n{context_block}\n\n"
            f"USER REQUEST ({mode.upper()}):\n{user_query}"
        )
        messages.append({"role": "user", "content": grounded_prompt})
        return base_system, messages, citations

    def _provider_order(self, private_mode: bool) -> list[str]:
        order: list[str] = []
        if not private_mode and self.settings.gemini_api_key:
            order.append("gemini")
        if self.settings.groq_api_key:
            order.append("groq")
        order.append("ollama")
        return order

    def _groq_models(self) -> list[str]:
        models = [self.settings.groq_model, *GROQ_FALLBACK_MODELS]
        deduped: list[str] = []
        for m in models:
            if m and m not in deduped:
                deduped.append(m)
        return deduped

    async def _call_gemini(
        self, system_prompt: str, messages: list[dict[str, str]], temperature: float, max_tokens: int
    ) -> tuple[str, str]:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.settings.gemini_api_key)
        contents = [
            types.Content(
                role="model" if m["role"] == "assistant" else "user",
                parts=[types.Part.from_text(text=m["content"])],
            )
            for m in messages
        ]

        def _invoke() -> str:
            resp = client.models.generate_content(
                model=self.settings.gemini_model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=temperature,
                    max_output_tokens=max_tokens,
                ),
            )
            return (resp.text or "").strip()

        last_exc: Exception | None = None
        for attempt, delay in enumerate((1.0, 0.0), start=1):
            try:
                return await asyncio.to_thread(_invoke), self.settings.gemini_model
            except Exception as exc:
                last_exc = exc
                if attempt == 1 and _is_transient_error(exc):
                    await asyncio.sleep(delay)
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    async def _call_groq(
        self, system_prompt: str, messages: list[dict[str, str]], temperature: float, max_tokens: int
    ) -> tuple[str, str]:
        from groq import AsyncGroq

        client = AsyncGroq(api_key=self.settings.groq_api_key)
        safe_messages = _trim_messages_for_groq(messages)
        last_exc: Exception | None = None

        for model_name in self._groq_models():
            try:
                resp = await client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "system", "content": system_prompt}, *safe_messages],
                    temperature=temperature,
                    max_tokens=min(max_tokens, 6000),
                )
                text = (resp.choices[0].message.content or "").strip()
                if text:
                    return text, model_name
            except Exception as exc:
                last_exc = exc
                logger.warning("Groq model '%s' failed: %s", model_name, exc)
        raise last_exc or RuntimeError("Groq returned empty output.")

    async def _call_ollama(
        self, system_prompt: str, messages: list[dict[str, str]], temperature: float
    ) -> tuple[str, str]:
        payload = {
            "model": self.settings.ollama_model,
            "messages": [{"role": "system", "content": system_prompt}, *messages],
            "stream": False,
            "options": {"temperature": temperature},
        }
        async with httpx.AsyncClient(timeout=180.0) as client:
            resp = await client.post(f"{self.settings.ollama_base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
            return str(data.get("message", {}).get("content", "")).strip(), self.settings.ollama_model

    async def generate(
        self,
        mode: str,
        user_query: str,
        contexts: list[RetrievedContext],
        history: list[dict[str, str]] | None = None,
        project_instructions: str = "",
        custom_options: dict[str, Any] | None = None,
        kg_signals: list[dict[str, Any]] | None = None,
        private_mode: bool = False,
        temperature: float = 0.25,
    ) -> SynthesisResult:
        if not contexts:
            return SynthesisResult(
                answer="No relevant passages were found in the selected sources. Upload documents in the Sources sidebar or enable more files.",
                provider="none",
                model="none",
                citations=[],
                kg_signals=[],
            )

        max_tokens = 8192 if mode in ("document", "qa_bank") else 4096
        system_prompt, messages, citations = self._build_messages(
            mode, user_query, contexts, history, project_instructions, custom_options, kg_signals
        )

        errors: list[str] = []
        for provider in self._provider_order(private_mode):
            try:
                if provider == "gemini":
                    answer, model = await self._call_gemini(system_prompt, messages, temperature, max_tokens)
                elif provider == "groq":
                    answer, model = await self._call_groq(system_prompt, messages, temperature, max_tokens)
                else:
                    answer, model = await self._call_ollama(system_prompt, messages, temperature)
                if answer:
                    return SynthesisResult(answer, provider, model, citations, kg_signals or [])
            except Exception as exc:
                logger.warning("Provider '%s' failed: %s", provider, exc)
                errors.append(f"{provider}: {exc}")

        raise RuntimeError(f"All LLM providers failed: {' | '.join(errors)}")

    async def stream_generate(
        self,
        mode: str,
        user_query: str,
        contexts: list[RetrievedContext],
        history: list[dict[str, str]] | None = None,
        project_instructions: str = "",
        custom_options: dict[str, Any] | None = None,
        kg_signals: list[dict[str, Any]] | None = None,
        private_mode: bool = False,
        temperature: float = 0.25,
    ) -> AsyncIterator[dict[str, Any]]:
        if not contexts:
            yield {"event": "citations", "data": []}
            yield {"event": "token", "data": "No relevant passages were found in the selected sources."}
            yield {"event": "done", "data": {"provider": "none", "model": "none"}}
            return

        max_tokens = 8192 if mode in ("document", "qa_bank") else 4096
        system_prompt, messages, citations = self._build_messages(
            mode, user_query, contexts, history, project_instructions, custom_options, kg_signals
        )
        yield {"event": "citations", "data": citations}

        for provider in self._provider_order(private_mode):
            emitted_any = False
            try:
                if provider == "gemini":
                    from google import genai
                    from google.genai import types

                    client = genai.Client(api_key=self.settings.gemini_api_key)
                    contents = [
                        types.Content(
                            role="model" if m["role"] == "assistant" else "user",
                            parts=[types.Part.from_text(text=m["content"])],
                        )
                        for m in messages
                    ]

                    for attempt in (1, 2):
                        queue: asyncio.Queue[str | None | Exception] = asyncio.Queue()
                        loop = asyncio.get_running_loop()

                        def _stream_worker() -> None:
                            try:
                                for part in client.models.generate_content_stream(
                                    model=self.settings.gemini_model,
                                    contents=contents,
                                    config=types.GenerateContentConfig(
                                        system_instruction=system_prompt,
                                        temperature=temperature,
                                        max_output_tokens=max_tokens,
                                    ),
                                ):
                                    if part.text:
                                        loop.call_soon_threadsafe(queue.put_nowait, part.text)
                                loop.call_soon_threadsafe(queue.put_nowait, None)
                            except Exception as exc:
                                loop.call_soon_threadsafe(queue.put_nowait, exc)

                        worker = asyncio.create_task(asyncio.to_thread(_stream_worker))
                        retry_needed = False
                        while True:
                            item = await queue.get()
                            if item is None:
                                break
                            if isinstance(item, Exception):
                                await worker
                                if attempt == 1 and not emitted_any and _is_transient_error(item):
                                    await asyncio.sleep(1.0)
                                    retry_needed = True
                                    break
                                raise item
                            emitted_any = True
                            yield {"event": "token", "data": item}

                        if retry_needed:
                            continue
                        await worker
                        yield {"event": "done", "data": {"provider": "gemini", "model": self.settings.gemini_model}}
                        return

                if provider == "groq":
                    from groq import AsyncGroq

                    client = AsyncGroq(api_key=self.settings.groq_api_key)
                    safe_messages = _trim_messages_for_groq(messages)
                    for model_name in self._groq_models():
                        try:
                            stream = await client.chat.completions.create(
                                model=model_name,
                                messages=[{"role": "system", "content": system_prompt}, *safe_messages],
                                temperature=temperature,
                                max_tokens=min(max_tokens, 6000),
                                stream=True,
                            )
                            async for chunk in stream:
                                delta = chunk.choices[0].delta.content if chunk.choices else None
                                if delta:
                                    emitted_any = True
                                    yield {"event": "token", "data": delta}
                            if emitted_any:
                                yield {"event": "done", "data": {"provider": "groq", "model": model_name}}
                                return
                        except Exception as exc:
                            if emitted_any:
                                raise
                            logger.warning("Groq streaming model '%s' failed: %s", model_name, exc)
                    continue

                answer, model = await self._call_ollama(system_prompt, messages, temperature)
                yield {"event": "token", "data": answer}
                yield {"event": "done", "data": {"provider": "ollama", "model": model}}
                return

            except Exception as exc:
                logger.warning("Streaming provider '%s' failed: %s", provider, exc)
                if emitted_any:
                    raise
                continue

        raise RuntimeError("All LLM providers failed during streaming synthesis.")

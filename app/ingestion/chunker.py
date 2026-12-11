from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.ingestion.parser import ParsedSection


@dataclass
class ChildChunkSpec:
    chunk_index: int
    content: str


@dataclass
class ParentChunkSpec:
    section_title: str
    page_start: int
    page_end: int
    content: str
    token_count: int
    bbox_provenance: list[dict[str, Any]] = field(default_factory=list)
    children: list[ChildChunkSpec] = field(default_factory=list)


def estimate_tokens(text: str) -> int:
    # Fast, C++-free token estimate (~1.33 tokens per whitespace-delimited word)
    return max(1, int(len(text.split()) * 1.33))


def _split_words_by_tokens(
    text: str, max_tokens: int, overlap_tokens: int
) -> list[str]:
    words = text.split()
    if not words:
        return []
    max_words = max(40, int(max_tokens / 1.33))
    overlap_words = min(int(overlap_tokens / 1.33), max_words // 3)
    step = max(1, max_words - overlap_words)

    spans: list[str] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + max_words)
        spans.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start += step
    return spans


def _format_packed_title(titles: list[str]) -> str:
    deduped: list[str] = []
    for t in titles:
        clean = t.strip()
        if clean and clean not in deduped:
            deduped.append(clean)
    if not deduped:
        return "Document Section"
    if len(deduped) == 1:
        return deduped[0]
    if len(deduped) == 2:
        return f"{deduped[0]} / {deduped[1]}"
    return f"{deduped[0]} (+{len(deduped) - 1} subsections)"


def _pack_sections(
    sections: list[ParsedSection],
    parent_min_tokens: int,
    parent_max_tokens: int,
) -> list[ParsedSection]:
    """
    Merge consecutive short lecture-note headings/subsections into dense
    parent windows (typically 600-1400 tokens) so each parent owns 3-5 children.
    """
    packed: list[ParsedSection] = []
    buf_titles: list[str] = []
    buf_blocks: list[str] = []
    buf_pages: list[int] = []
    buf_bboxes: list[dict[str, Any]] = []
    buf_tokens = 0

    def flush_buffer() -> None:
        nonlocal buf_titles, buf_blocks, buf_pages, buf_bboxes, buf_tokens
        if not buf_blocks:
            return
        packed.append(
            ParsedSection(
                section_title=_format_packed_title(buf_titles),
                content="\n\n".join(buf_blocks).strip(),
                page_start=min(buf_pages) if buf_pages else 1,
                page_end=max(buf_pages) if buf_pages else 1,
                bbox_provenance=list(buf_bboxes),
            )
        )
        buf_titles = []
        buf_blocks = []
        buf_pages = []
        buf_bboxes = []
        buf_tokens = 0

    for sec in sections:
        block = (
            f"### {sec.section_title}\n{sec.content}".strip()
            if sec.section_title
            else sec.content.strip()
        )
        sec_tokens = estimate_tokens(block)

        # Oversized standalone section: flush current buffer first, pass through for splitting
        if sec_tokens >= parent_max_tokens:
            flush_buffer()
            packed.append(
                ParsedSection(
                    section_title=sec.section_title or "Document Section",
                    content=block,
                    page_start=sec.page_start,
                    page_end=sec.page_end,
                    bbox_provenance=list(sec.bbox_provenance),
                )
            )
            continue

        # Flush if adding this section would overflow parent_max_tokens
        if buf_blocks and (buf_tokens + sec_tokens > parent_max_tokens):
            flush_buffer()

        buf_titles.append(sec.section_title)
        buf_blocks.append(block)
        buf_pages.extend([sec.page_start, sec.page_end])
        buf_bboxes.extend(sec.bbox_provenance)
        buf_tokens += sec_tokens

        # Once buffer reaches comfortable density near upper band, flush cleanly
        if buf_tokens >= max(parent_min_tokens, int(parent_max_tokens * 0.78)):
            flush_buffer()

    flush_buffer()

    # Absorb a tiny trailing parent into the previous one if it fits comfortably
    if len(packed) >= 2:
        last_tok = estimate_tokens(packed[-1].content)
        prev_tok = estimate_tokens(packed[-2].content)
        if last_tok < parent_min_tokens // 2 and (prev_tok + last_tok) <= int(parent_max_tokens * 1.15):
            tail = packed.pop()
            prev = packed[-1]
            prev.section_title = _format_packed_title([prev.section_title, tail.section_title])
            prev.content = f"{prev.content}\n\n{tail.content}".strip()
            prev.page_end = max(prev.page_end, tail.page_end)
            prev.bbox_provenance.extend(tail.bbox_provenance)

    return packed


def build_hierarchical_chunks(
    sections: list[ParsedSection],
    parent_min_tokens: int = 550,
    parent_max_tokens: int = 1400,
    child_max_tokens: int = 280,
    child_overlap_tokens: int = 45,
) -> list[ParentChunkSpec]:
    packed_sections = _pack_sections(
        sections,
        parent_min_tokens=parent_min_tokens,
        parent_max_tokens=parent_max_tokens,
    )

    parents: list[ParentChunkSpec] = []
    global_child_idx = 0

    for sec in packed_sections:
        if estimate_tokens(sec.content) <= parent_max_tokens:
            parent_texts = [sec.content]
        else:
            parent_texts = _split_words_by_tokens(
                sec.content, max_tokens=parent_max_tokens, overlap_tokens=80
            )

        for part_idx, p_text in enumerate(parent_texts):
            title = (
                sec.section_title
                if len(parent_texts) == 1
                else f"{sec.section_title} (Part {part_idx + 1})"
            )
            child_spans = _split_words_by_tokens(
                p_text,
                max_tokens=child_max_tokens,
                overlap_tokens=child_overlap_tokens,
            )

            children: list[ChildChunkSpec] = []
            for span in child_spans:
                contextualized = f"[{title}] {span}"
                children.append(
                    ChildChunkSpec(chunk_index=global_child_idx, content=contextualized)
                )
                global_child_idx += 1

            parents.append(
                ParentChunkSpec(
                    section_title=title,
                    page_start=sec.page_start,
                    page_end=sec.page_end,
                    content=p_text,
                    token_count=estimate_tokens(p_text),
                    bbox_provenance=sec.bbox_provenance,
                    children=children,
                )
            )

    return parents

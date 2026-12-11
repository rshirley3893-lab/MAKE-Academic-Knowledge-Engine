from __future__ import annotations

import logging
import mimetypes
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    AcceleratorDevice,
    AcceleratorOptions,
    PdfPipelineOptions,
    TableFormerMode,
)
from docling.document_converter import (
    DocumentConverter,
    ImageFormatOption,
    PdfFormatOption,
)

from app.config import get_settings

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}
OFFICE_EXTENSIONS = {".docx", ".pptx", ".xlsx"}
TEXT_EXTENSIONS = {".txt", ".md", ".markdown", ".html", ".htm", ".csv", ".adoc"}
SUPPORTED_EXTENSIONS = {".pdf"} | OFFICE_EXTENSIONS | IMAGE_EXTENSIONS | TEXT_EXTENSIONS


@dataclass
class ParsedSection:
    section_title: str
    content: str
    page_start: int
    page_end: int
    bbox_provenance: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ParsedDocument:
    title: str
    file_type: str
    sections: list[ParsedSection]
    num_pages: int
    used_ocr: bool = False


class DoclingParser:
    """
    Fast multi-format parser supporting PDF, DOCX, PPTX, XLSX, Markdown, HTML, TXT, and Images.
    - Born-digital PDFs bypass OCR via PyPdfiumDocumentBackend + TableFormerMode.FAST.
    - Scanned PDFs (<40 chars/page) and standalone images automatically invoke the OCR pipeline.
    - Standalone images are optionally enriched with Gemini Flash vision descriptions when configured.
    """

    def __init__(self, num_threads: int = 4, enable_vision_caption: bool = True) -> None:
        self._num_threads = num_threads
        self._enable_vision_caption = enable_vision_caption
        self._fast_converter: DocumentConverter | None = None
        self._ocr_converter: DocumentConverter | None = None

    def _get_fast_converter(self) -> DocumentConverter:
        if self._fast_converter is None:
            pdf_opts = PdfPipelineOptions(
                do_ocr=False,
                do_table_structure=True,
                generate_page_images=False,
                generate_picture_images=False,
            )
            pdf_opts.table_structure_options.mode = TableFormerMode.FAST
            pdf_opts.table_structure_options.do_cell_matching = True
            pdf_opts.accelerator_options = AcceleratorOptions(
                num_threads=self._num_threads,
                device=AcceleratorDevice.CPU,
            )

            self._fast_converter = DocumentConverter(
                allowed_formats=[
                    InputFormat.PDF,
                    InputFormat.DOCX,
                    InputFormat.PPTX,
                    InputFormat.XLSX,
                    InputFormat.HTML,
                    InputFormat.MD,
                    InputFormat.CSV,
                    InputFormat.ASCIIDOC,
                ],
                format_options={
                    InputFormat.PDF: PdfFormatOption(
                        pipeline_options=pdf_opts,
                        backend=PyPdfiumDocumentBackend,
                    ),
                },
            )
        return self._fast_converter

    def _get_ocr_converter(self) -> DocumentConverter:
        if self._ocr_converter is None:
            ocr_opts = PdfPipelineOptions(
                do_ocr=True,
                do_table_structure=True,
                generate_page_images=False,
            )
            ocr_opts.table_structure_options.mode = TableFormerMode.FAST
            ocr_opts.accelerator_options = AcceleratorOptions(
                num_threads=self._num_threads,
                device=AcceleratorDevice.CPU,
            )

            self._ocr_converter = DocumentConverter(
                allowed_formats=[InputFormat.PDF, InputFormat.IMAGE],
                format_options={
                    InputFormat.PDF: PdfFormatOption(pipeline_options=ocr_opts),
                    InputFormat.IMAGE: ImageFormatOption(pipeline_options=ocr_opts),
                },
            )
        return self._ocr_converter

    def _caption_image_with_gemini(self, file_path: Path) -> str:
        settings = get_settings()
        if not self._enable_vision_caption or not settings.gemini_api_key:
            return ""
        try:
            from google import genai
            from google.genai import types

            mime_type, _ = mimetypes.guess_type(str(file_path))
            mime_type = mime_type or "image/png"
            client = genai.Client(api_key=settings.gemini_api_key)
            resp = client.models.generate_content(
                model=settings.gemini_model,
                contents=[
                    types.Part.from_bytes(data=file_path.read_bytes(), mime_type=mime_type),
                    (
                        "Describe this academic diagram, slide, equation, or figure in structured "
                        "technical detail. Transcribe mathematical formulas in LaTeX, preserve all "
                        "axis labels, nodes, arrows, and key relationships."
                    ),
                ],
            )
            return (resp.text or "").strip()
        except Exception as exc:
            logger.warning("Vision caption skipped for %s: %s", file_path.name, exc)
            return ""

    def _extract_sections(self, doc: Any, file_path: Path, file_type: str, used_ocr: bool) -> ParsedDocument:
        sections: list[ParsedSection] = []
        current_title = "Overview"
        current_blocks: list[str] = []
        current_pages: list[int] = []
        current_bboxes: list[dict[str, Any]] = []
        doc_title = file_path.stem.replace("_", " ").replace("-", " ").strip()
        seen_title = False

        def flush_section() -> None:
            text = "\n\n".join(b for b in current_blocks if b.strip()).strip()
            if not text:
                return
            p_start = min(current_pages) if current_pages else 1
            p_end = max(current_pages) if current_pages else p_start
            sections.append(
                ParsedSection(
                    section_title=current_title,
                    content=text,
                    page_start=p_start,
                    page_end=p_end,
                    bbox_provenance=list(current_bboxes),
                )
            )

        for item, _level in doc.iterate_items():
            label_obj = getattr(item, "label", "")
            label = str(getattr(label_obj, "value", label_obj)).lower()

            item_pages: list[int] = []
            for prov in getattr(item, "prov", []) or []:
                page_no = getattr(prov, "page_no", None)
                if page_no is not None:
                    item_pages.append(int(page_no))
                bbox = getattr(prov, "bbox", None)
                if bbox is not None and page_no is not None:
                    current_bboxes.append(
                        {
                            "page": int(page_no),
                            "l": round(float(getattr(bbox, "l", 0.0)), 2),
                            "t": round(float(getattr(bbox, "t", 0.0)), 2),
                            "r": round(float(getattr(bbox, "r", 0.0)), 2),
                            "b": round(float(getattr(bbox, "b", 0.0)), 2),
                        }
                    )

            if label == "title" and not seen_title:
                raw_title = (getattr(item, "text", "") or "").strip()
                if raw_title:
                    doc_title = raw_title
                    seen_title = True
                continue

            if "section_header" in label or "heading" in label:
                header_text = (getattr(item, "text", "") or "").strip()
                if header_text:
                    flush_section()
                    current_title = header_text
                    current_blocks = []
                    current_pages = list(item_pages)
                    current_bboxes = []
                continue

            if "table" in label and hasattr(item, "export_to_markdown"):
                try:
                    block_text = item.export_to_markdown(doc=doc)
                except TypeError:
                    block_text = item.export_to_markdown()
            else:
                block_text = (getattr(item, "text", "") or "").strip()

            if block_text:
                current_blocks.append(block_text)
                current_pages.extend(item_pages)

        flush_section()

        if not sections:
            full_md = doc.export_to_markdown().strip()
            if full_md:
                sections.append(
                    ParsedSection(
                        section_title="Full Document",
                        content=full_md,
                        page_start=1,
                        page_end=max(len(getattr(doc, "pages", {}) or {}), 1),
                    )
                )

        num_pages = max(
            (s.page_end for s in sections),
            default=len(getattr(doc, "pages", {}) or {}) or 1,
        )
        return ParsedDocument(
            title=doc_title,
            file_type=file_type,
            sections=sections,
            num_pages=num_pages,
            used_ocr=used_ocr,
        )

    def parse(self, file_path: Path) -> ParsedDocument:
        ext = file_path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{ext}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}"
            )
        file_type = ext.lstrip(".")

        # 1. Plain text fast path (no Docling overhead)
        if ext == ".txt":
            text = file_path.read_text(encoding="utf-8", errors="ignore").strip()
            sections = (
                [ParsedSection(section_title="Document Text", content=text, page_start=1, page_end=1)]
                if text
                else []
            )
            return ParsedDocument(
                title=file_path.stem.replace("_", " ").strip(),
                file_type="txt",
                sections=sections,
                num_pages=1,
                used_ocr=False,
            )

        # 2. Standalone Images (Docling OCR + optional Gemini Flash visual caption)
        if ext in IMAGE_EXTENSIONS:
            ocr_result = self._get_ocr_converter().convert(str(file_path))
            parsed = self._extract_sections(ocr_result.document, file_path, file_type, used_ocr=True)
            vision_desc = self._caption_image_with_gemini(file_path)
            if vision_desc:
                parsed.sections.append(
                    ParsedSection(
                        section_title=f"Visual Diagram Analysis ({file_path.name})",
                        content=vision_desc,
                        page_start=1,
                        page_end=1,
                    )
                )
            return parsed

        # 3. Digital PDFs, DOCX, PPTX, XLSX, HTML, Markdown (fast no-OCR path)
        fast_result = self._get_fast_converter().convert(str(file_path))
        parsed = self._extract_sections(fast_result.document, file_path, file_type, used_ocr=False)

        # 4. Automatic scanned-PDF fallback if text layer is virtually empty
        if ext == ".pdf":
            total_chars = sum(len(s.content.strip()) for s in parsed.sections)
            chars_per_page = total_chars / max(parsed.num_pages, 1)
            if chars_per_page < 40:
                logger.info(
                    "Detected scanned PDF (%s, %.1f chars/page); retrying with OCR...",
                    file_path.name,
                    chars_per_page,
                )
                ocr_result = self._get_ocr_converter().convert(str(file_path))
                parsed = self._extract_sections(
                    ocr_result.document, file_path, file_type, used_ocr=True
                )

        return parsed

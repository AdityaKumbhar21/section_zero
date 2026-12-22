"""Types shared by the chunking modules.

A Chunk is a thin, JSON-serialisable record. It converts to a LangChain
``Document`` on demand (``to_document``) so the rest of the pipeline can stay in
LangChain terms, while the build step writes plain JSONL that is easy to diff,
eyeball and re-run.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, asdict
from typing import Any

# A token counter: text in, token count out. Injected rather than imported so
# the splitting logic never depends on a particular tokenizer, and tests can
# pass a trivial one. See tokenizers.py for the implementations.
TokenCounter = Callable[[str], int]

# chunk_type values
WHOLE = "whole"
SUBSECTION = "subsection"
CLAUSE = "clause"
DEFINITION = "definition"
TABLE_ROW = "table_row"
TABLE_NOTE = "table_note"
FALLBACK = "fallback"


@dataclass
class Chunk:
    chunk_id: str
    parent_id: str
    chunk_index: int
    chunk_total: int
    chunk_type: str
    text: str                      # the chunk body, without the context header
    header: str                    # the context header line
    # provenance / filters, carried through from the parsed record
    doc: str = ""
    doc_label: str = ""
    kind: str = ""
    number: str = ""
    heading: str = ""
    chapter_number: str = ""
    chapter_title: str = ""
    part_number: str = ""
    part_title: str = ""
    sub_part_letter: str = ""
    sub_part_title: str = ""
    see_section: str = ""
    subsection_path: str = ""      # e.g. "(1)(a)" — where this sits in the unit
    defined_term: str = ""         # for DEFINITION chunks
    row: str = ""                  # for TABLE_ROW chunks, the Sl. No.
    source_url: str = ""
    pdf_pages: list[int] = field(default_factory=list)
    footnotes: list[str] = field(default_factory=list)   # not embedded
    content_hash: str = ""         # sha256 of this chunk's embed_text
    parent_content_hash: str = ""  # sha256 of the whole record's text
    formula_fixed: bool = False
    has_table: bool = False
    has_image: bool = False
    n_tokens: int = 0

    @property
    def embed_text(self) -> str:
        """What actually gets embedded: context header + body."""
        return f"{self.header}\n\n{self.text}" if self.header else self.text

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["embed_text"] = self.embed_text
        return d

    def to_document(self):
        """Convert to a LangChain Document (imported lazily: the build step
        does not need LangChain installed to produce JSONL)."""
        from langchain_core.documents import Document

        meta = self.to_dict()
        for k in ("text", "embed_text"):
            meta.pop(k, None)
        return Document(page_content=self.embed_text, metadata=meta, id=self.chunk_id)

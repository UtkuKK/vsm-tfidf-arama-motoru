"""
Cranfield koleksiyonunu (TREC XML formatı) okuyan modül.

Koleksiyon:
    - cran.all.1400.xml : 1400 havacılık/aerodinamik makale özeti
    - cran.qry.xml      : 225 sorgu
    - cranqrel.trec.txt : İlgililik etiketleri (qrels), TREC formatında
                          "sorgu_no  0  doküman_no  ilgililik"

Not: qrels dosyasındaki sorgu numaraları 1..225 şeklinde SIRALIDIR,
sorgu dosyasındaki <num> alanı ise atlamalıdır (1, 2, 4, 8, ...).
Bu yüzden sorgulara dosyadaki sıralarına göre 1..225 kimliği veriyoruz.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "cranfield"


@dataclass
class Document:
    doc_id: int
    title: str
    author: str
    text: str

    @property
    def full_text(self) -> str:
        """İndekslenecek metin: başlık + gövde (Cranfield'da gövde başlığı da içerir)."""
        return self.text if self.title.strip() in self.text else f"{self.title} {self.text}"


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _tag(block: str, tag: str) -> str:
    m = re.search(rf"<{tag}>(.*?)</{tag}>", block, flags=re.S)
    return _clean(m.group(1)) if m else ""


def load_documents(data_dir: Path = DEFAULT_DATA_DIR) -> dict[int, Document]:
    """Dokümanları {doc_id: Document} sözlüğü olarak döndürür."""
    raw = (Path(data_dir) / "cran.all.1400.xml").read_text(encoding="utf-8", errors="replace")
    docs: dict[int, Document] = {}
    for block in re.findall(r"<doc>(.*?)</doc>", raw, flags=re.S):
        doc_id = int(_tag(block, "docno"))
        docs[doc_id] = Document(
            doc_id=doc_id,
            title=_tag(block, "title"),
            author=_tag(block, "author"),
            text=_tag(block, "text"),
        )
    return docs


def load_queries(data_dir: Path = DEFAULT_DATA_DIR) -> dict[int, str]:
    """Sorguları {sorgu_id (1..225): sorgu metni} olarak döndürür."""
    raw = (Path(data_dir) / "cran.qry.xml").read_text(encoding="utf-8", errors="replace")
    queries: dict[int, str] = {}
    for i, block in enumerate(re.findall(r"<top>(.*?)</top>", raw, flags=re.S), start=1):
        queries[i] = _tag(block, "title")
    return queries


def load_qrels(data_dir: Path = DEFAULT_DATA_DIR) -> dict[int, set[int]]:
    """İlgili dokümanları {sorgu_id: {doc_id, ...}} olarak döndürür (ilgililik > 0 olanlar)."""
    qrels: dict[int, set[int]] = {}
    for line in (Path(data_dir) / "cranqrel.trec.txt").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 4:
            continue
        qid, _, did, rel = (int(p) for p in parts)
        if rel > 0:
            qrels.setdefault(qid, set()).add(did)
    return qrels

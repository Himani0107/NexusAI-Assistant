import io
import re
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


class DocumentRAGEngine:
    def __init__(self):
        self.store = {}
        self.default_key = "__active_doc__"

    def ingest_file(self, file_stream, filename: str) -> int:
        file_bytes = file_stream.read()
        pages_text = []

        if filename.lower().endswith(".pdf"):
            reader = PdfReader(io.BytesIO(file_bytes))
            for idx, page in enumerate(reader.pages, start=1):
                text = (page.extract_text() or "").strip()
                if text:
                    pages_text.append((idx, text))
        else:
            text = file_bytes.decode("utf-8", errors="ignore").strip()
            if text:
                pages_text.append((1, text))

        if not pages_text:
            return 0

        chunks = []
        for page_num, text in pages_text:
            words = text.split()
            chunk_size = 180
            overlap = 30
            for start in range(0, len(words), chunk_size - overlap):
                chunk_str = " ".join(words[start : start + chunk_size])
                if chunk_str.strip():
                    chunks.append({"page": page_num, "text": chunk_str})

        vectorizer = TfidfVectorizer(stop_words="english")
        matrix = vectorizer.fit_transform([c["text"] for c in chunks])

        self.store[self.default_key] = {
            "filename": filename,
            "chunks": chunks,
            "vectorizer": vectorizer,
            "matrix": matrix,
        }
        return len(chunks)

    def retrieve(self, query: str, top_k: int = 4):
        doc = self.store.get(self.default_key)
        if not doc:
            return []

        all_chunks = doc["chunks"]
        q_lower = query.lower().rstrip("?.!")

        # 1. Exact page or page-range lookup (e.g. "page 14 to 18" or "page 5")
        range_match = re.search(r"pages?\s*(\d+)\s*(?:to|-|through)\s*(\d+)", q_lower)
        single_match = re.search(r"page\s*(\d+)", q_lower)

        if range_match:
            start_p, end_p = int(range_match.group(1)), int(range_match.group(2))
            page_chunks = [
                {**c, "score": 1.0}
                for c in all_chunks
                if start_p <= c["page"] <= end_p
            ]
            if page_chunks:
                return page_chunks[:20]
        elif single_match:
            target_p = int(single_match.group(1))
            page_chunks = [
                {**c, "score": 1.0}
                for c in all_chunks
                if c["page"] == target_p
            ]
            if page_chunks:
                return page_chunks

        # 2. Whole-document summary mode: cover EVERY page in the document (up to 25 pages)
        summary_triggers = (
            "summarize", "summary", "overview", "gist",
            "key points", "main topics", "what is this", "explain the pdf"
        )
        if any(phrase in q_lower for phrase in summary_triggers):
            seen_pages = set()
            page_summaries = []
            for c in all_chunks:
                if c["page"] not in seen_pages:
                    seen_pages.add(c["page"])
                    compact_text = " ".join(c["text"].split()[:100])
                    page_summaries.append({
                        "page": c["page"],
                        "text": compact_text,
                        "score": 1.0,
                    })
                    if len(page_summaries) >= 25:
                        break
            return page_summaries

        # 3. Specific Q&A mode: TF-IDF cosine similarity search
        q_vec = doc["vectorizer"].transform([query])
        scores = cosine_similarity(q_vec, doc["matrix"]).flatten()
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            if scores[idx] > 0.05:
                chunk = dict(all_chunks[idx])
                chunk["score"] = round(float(scores[idx]), 3)
                results.append(chunk)

        # Fallback to opening chunks if user asks generally about the uploaded doc
        doc_words = {
            "document", "pdf", "file", "uploaded", "text", "notes"
        }
        cleaned_words = q_lower.split()
        if not results and any(w in doc_words for w in cleaned_words):
            for c in all_chunks[:top_k]:
                chunk = dict(c)
                chunk["score"] = 0.0
                results.append(chunk)

        return results

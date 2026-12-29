"""
ChromaDB-powered RAG (Retrieval-Augmented Generation) module for SupportPilot.

Loads QuickCart's policy document (data/policies.txt) and FAQs (data/faqs.txt),
chunks them meaningfully with metadata, embeds them with a fast local offline-ready
embedding function (no external HuggingFace download required), and persists them
in ChromaDB so policy retrieval is accurate, fast, and reliable.
"""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

from config import Config


class KnowledgeBaseError(Exception):
    """Raised when the knowledge base files or ChromaDB store cannot be accessed."""


# Light synonym expansion helps short customer questions match policy wording
_SYNONYMS: dict[str, list[str]] = {
    "late": ["delayed", "delay", "overdue"],
    "delay": ["delayed", "late", "overdue"],
    "delayed": ["delay", "late", "shipping"],
    "broken": ["damaged", "defective"],
    "cracked": ["damaged", "defective"],
    "damaged": ["broken", "defective", "damage"],
    "defective": ["damaged", "broken", "replacement"],
    "missing": ["absent", "incomplete", "partially"],
    "cancel": ["cancellation", "cancelled", "stop"],
    "cancelled": ["cancel", "cancellation", "refund"],
    "money": ["refund", "payment", "reimbursement"],
    "refund": ["money", "reimbursement", "return"],
    "return": ["returns", "exchange", "replacement"],
    "track": ["tracking", "status", "where"],
    "shipping": ["delivery", "transit", "courier"],
    "delivery": ["shipping", "delivered", "transit"],
    "human": ["agent", "specialist", "escalate", "escalation"],
    "escalate": ["escalation", "human", "specialist", "manager"],
    "fraud": ["unauthorized", "scam", "security", "charge"],
    "scam": ["fraud", "unauthorized", "escalation"],
    "cod": ["cash", "delivery", "upi", "bank"],
}

_STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "to", "of",
    "in", "on", "for", "with", "at", "by", "from", "as", "or", "and", "it",
    "this", "that", "i", "my", "me", "we", "our", "you", "your", "do", "does",
    "did", "can", "could", "would", "should", "will", "what", "when", "how",
    "if", "have", "has", "had", "about", "please", "hi", "hello", "hey",
}


class LocalHashEmbeddingFunction(EmbeddingFunction[Documents]):
    """
    Deterministic 384-dim offline embedding function using hashed unigrams,
    bigrams, and lightweight e-commerce synonym expansion.

    Why use this instead of ChromaDB's default ONNX download?
    - Zero network download failures during offline demos or automated tests.
    - Instant startup time (milliseconds instead of downloading ~80MB).
    - Consistent cosine similarity inside ChromaDB's real vector index.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    @staticmethod
    def name() -> str:
        return "local-hash-tfidf-v1"

    def get_config(self) -> dict[str, Any]:
        return {"dim": self.dim}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "LocalHashEmbeddingFunction":
        return LocalHashEmbeddingFunction(dim=int(config.get("dim", 384)))

    def _tokenize(self, text: str) -> list[str]:
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        filtered = [t for t in tokens if len(t) > 1 and t not in _STOP_WORDS]
        expanded: list[str] = []
        for token in filtered:
            expanded.append(token)
            # Lightweight stemming for common English suffixes
            if token.endswith("ing") and len(token) > 5:
                expanded.append(token[:-3])
            elif token.endswith("ed") and len(token) > 4:
                expanded.append(token[:-2])
            elif token.endswith("es") and len(token) > 4:
                expanded.append(token[:-2])
            elif token.endswith("s") and len(token) > 3:
                expanded.append(token[:-1])
            # Add domain synonyms with slightly lower weight handled below
            for syn in _SYNONYMS.get(token, []):
                expanded.append(f"__syn__{syn}")
        return expanded

    def _embed_text(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = self._tokenize(text)
        if not tokens:
            return vec

        core_tokens: list[str] = []
        for tok in tokens:
            if tok.startswith("__syn__"):
                feature = tok[7:]
                weight = 0.45
            else:
                feature = tok
                weight = 1.0
                core_tokens.append(tok)
            self._add_feature(vec, f"u:{feature}", weight)

        # Word bigrams preserve short phrases like "return window" or "missing item"
        for i in range(len(core_tokens) - 1):
            bigram = f"b:{core_tokens[i]}_{core_tokens[i + 1]}"
            self._add_feature(vec, bigram, 0.7)

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def _add_feature(self, vec: list[float], feature: str, weight: float) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % self.dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign * weight

    def __call__(self, input: Documents) -> Embeddings:
        return [self._embed_text(doc) for doc in input]


class KnowledgeBaseRAG:
    """ChromaDB wrapper that indexes QuickCart policies/FAQs and retrieves matches."""

    def __init__(
        self,
        chroma_dir: Path | str | None = None,
        collection_name: str | None = None,
        policies_path: Path | str | None = None,
        faqs_path: Path | str | None = None,
    ) -> None:
        self.chroma_dir = Path(chroma_dir) if chroma_dir is not None else Config.CHROMA_DIR
        self.collection_name = collection_name or Config.CHROMA_COLLECTION_NAME
        self.policies_path = Path(policies_path) if policies_path is not None else Config.POLICIES_PATH
        self.faqs_path = Path(faqs_path) if faqs_path is not None else Config.FAQS_PATH
        self._embedding_fn = LocalHashEmbeddingFunction()
        self._client: chromadb.PersistentClient | None = None
        self._collection = None

    def _get_collection(self):
        if self._collection is not None:
            return self._collection
        try:
            self.chroma_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self.chroma_dir))
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                embedding_function=self._embedding_fn,
                metadata={"hnsw:space": "cosine"},
            )
            return self._collection
        except Exception as exc:
            raise KnowledgeBaseError(f"Failed to initialize ChromaDB vector store: {exc}") from exc

    def _load_documents(self) -> list[dict[str, Any]]:
        """Parse policies.txt and faqs.txt into structured RAG chunks."""
        docs: list[dict[str, Any]] = []

        if not self.policies_path.exists() and not self.faqs_path.exists():
            raise KnowledgeBaseError(
                "Knowledge base files are missing. Expected data/policies.txt and/or data/faqs.txt."
            )

        if self.policies_path.exists():
            text = self.policies_path.read_text(encoding="utf-8")
            sections = re.split(r"\[SECTION:\s*(.+?)\]", text)
            # sections[0] is preamble; pairs follow: title, body
            for i in range(1, len(sections), 2):
                title = sections[i].strip()
                body = sections[i + 1].strip() if i + 1 < len(sections) else ""
                if not body:
                    continue
                content = f"{title}\n{body}"
                docs.append(
                    {
                        "id": f"policy-{i // 2 + 1}",
                        "content": content,
                        "metadata": {
                            "source": self.policies_path.name,
                            "section": title,
                            "doc_type": "policy",
                        },
                    }
                )

        if self.faqs_path.exists():
            text = self.faqs_path.read_text(encoding="utf-8")
            blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
            for idx, block in enumerate(blocks, start=1):
                q_match = re.search(r"Q:\s*(.+)", block)
                section = q_match.group(1).strip()[:80] if q_match else f"FAQ #{idx}"
                docs.append(
                    {
                        "id": f"faq-{idx}",
                        "content": block,
                        "metadata": {
                            "source": self.faqs_path.name,
                            "section": section,
                            "doc_type": "faq",
                        },
                    }
                )

        if not docs:
            raise KnowledgeBaseError("Knowledge base files exist but contain no indexable entries.")
        return docs

    def index_knowledge_base(self, force_reindex: bool = False) -> int:
        """Index QuickCart knowledge base documents into ChromaDB."""
        docs = self._load_documents()
        collection = self._get_collection()

        current_count = collection.count()
        if current_count > 0 and not force_reindex:
            return current_count

        if force_reindex and current_count > 0:
            existing = collection.get()
            if existing.get("ids"):
                collection.delete(ids=existing["ids"])

        collection.upsert(
            ids=[d["id"] for d in docs],
            documents=[d["content"] for d in docs],
            metadatas=[d["metadata"] for d in docs],
        )
        return collection.count()

    def count(self) -> int:
        """Return total number of indexed chunks in ChromaDB."""
        try:
            return int(self._get_collection().count())
        except KnowledgeBaseError:
            return 0

    def search(
        self,
        query: str,
        top_k: int | None = None,
        min_similarity: float | None = None,
    ) -> dict[str, Any]:
        """
        Retrieve relevant QuickCart policy/FAQ chunks from ChromaDB.

        Returns a structured dictionary indicating whether the knowledge base
        has sufficient information to answer the query.
        """
        clean_query = (query or "").strip()
        if not clean_query:
            return {
                "found": False,
                "sufficient_info": False,
                "query": "",
                "results": [],
                "message": "Empty search query provided.",
            }

        k = top_k if top_k is not None else Config.RAG_TOP_K
        threshold = min_similarity if min_similarity is not None else Config.RAG_MIN_SIMILARITY

        try:
            collection = self._get_collection()
            if collection.count() == 0:
                self.index_knowledge_base()
            total_docs = collection.count()
            if total_docs == 0:
                return {
                    "found": False,
                    "sufficient_info": False,
                    "query": clean_query,
                    "results": [],
                    "message": "Knowledge base is currently empty.",
                }

            raw = collection.query(
                query_texts=[clean_query],
                n_results=min(k, total_docs),
                include=["documents", "metadatas", "distances"],
            )
        except KnowledgeBaseError as exc:
            return {
                "found": False,
                "sufficient_info": False,
                "query": clean_query,
                "results": [],
                "error": str(exc),
                "message": f"Knowledge base unavailable: {exc}",
            }
        except Exception as exc:
            return {
                "found": False,
                "sufficient_info": False,
                "query": clean_query,
                "results": [],
                "error": str(exc),
                "message": f"RAG retrieval error: {exc}",
            }

        docs_list = (raw.get("documents") or [[]])[0]
        meta_list = (raw.get("metadatas") or [[]])[0]
        dist_list = (raw.get("distances") or [[]])[0]
        id_list = (raw.get("ids") or [[]])[0]

        matches: list[dict[str, Any]] = []
        for doc_id, content, meta, dist in zip(id_list, docs_list, meta_list, dist_list):
            # Chroma cosine distance is (1 - cosine_similarity)
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            if similarity >= threshold:
                matches.append(
                    {
                        "id": doc_id,
                        "content": content,
                        "source": (meta or {}).get("source", "knowledge_base"),
                        "section": (meta or {}).get("section", "General"),
                        "doc_type": (meta or {}).get("doc_type", "info"),
                        "score": round(similarity, 3),
                    }
                )

        if not matches:
            return {
                "found": False,
                "sufficient_info": False,
                "query": clean_query,
                "results": [],
                "message": (
                    "The QuickCart knowledge base does not contain sufficient information "
                    "to answer this question accurately. Please let the customer know and "
                    "offer to escalate or create a support ticket."
                ),
            }

        return {
            "found": True,
            "sufficient_info": True,
            "query": clean_query,
            "results": matches,
            "message": f"Found {len(matches)} relevant knowledge base snippet(s).",
        }

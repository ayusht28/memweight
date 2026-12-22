"""MemoryService: ties storage, security, scoring, forgetting and the LLM together."""
from __future__ import annotations

import re
import threading
from dataclasses import asdict, dataclass

from memweight.config import Config
from memweight.context import STRATEGIES, Selection, select
from memweight.embeddings import Embedder, cosine_scores
from memweight.forgetting import decide
from memweight.llm import generate_reply
from memweight.scoring import Weights, estimate_importance, features, load_weights, score
from memweight.security import ScanResult, scan
from memweight.store import Memory, Store

_SENTENCES = re.compile(r"(?<=[.!?])\s+|\n+")
_SELF = re.compile(r"\b(i|i'm|my|me|we|our|remember)\b", re.IGNORECASE)


@dataclass(frozen=True)
class AddResult:
    memory: Memory
    pii_kinds: list[str]
    quarantined: bool
    reasons: list[str]


@dataclass(frozen=True)
class ContextResult:
    selection: Selection
    full_tokens: int
    tokens_saved: int


@dataclass(frozen=True)
class ChatResult:
    reply: str | None
    context: ContextResult
    saved: list[AddResult]


@dataclass(frozen=True)
class ForgetReport:
    kept: list[int]
    shortened: list[int]
    deleted: list[int]
    dry_run: bool


def extract_facts(message: str) -> list[str]:
    facts: list[str] = []
    for part in _SENTENCES.split(message):
        sentence = part.strip()
        if len(sentence.split()) >= 3 and not sentence.endswith("?") and _SELF.search(sentence):
            facts.append(sentence)
    return facts


class MemoryService:
    def __init__(self, store: Store, embedder: Embedder, config: Config) -> None:
        stored = store.get_setting("embedder")
        if stored is None:
            store.set_setting("embedder", embedder.name)
        elif stored != embedder.name:
            raise RuntimeError(
                f"database was built with embedder {stored!r}, not {embedder.name!r}"
            )
        self.store = store
        self.embedder = embedder
        self.config = config
        self._lock = threading.RLock()

    def _save(
        self, text: str, result: ScanResult, *, now: float, message_id: int,
        importance: float | None = None,
    ) -> AddResult:
        """Store already-masked text as a memory, carrying the scan verdict."""
        kinds = [k for k in result.pii_kinds if f"[{k.upper()}]" in text]
        memory = self.store.add_memory(
            text=text,
            embedding=self.embedder.embed([text])[0],
            importance=estimate_importance(text) if importance is None else importance,
            now=now,
            message_id=message_id,
            status="quarantined" if result.poisoned else "active",
            pii_kinds=kinds,
            poison_score=result.poison_score,
            reasons=result.reasons,
        )
        return AddResult(memory, kinds, result.poisoned, list(result.reasons))

    def add_memory(
        self, text: str, *, now: float, importance: float | None = None, role: str = "user"
    ) -> AddResult:
        if not text.strip():
            raise ValueError("text must not be empty")
        if importance is not None and not 0.0 <= importance <= 1.0:
            raise ValueError("importance must be in [0, 1]")
        result = scan(text.strip())
        with self._lock:
            message_id = self.store.add_message(
                role, result.masked_text, now=now, quarantined=result.poisoned
            )
            return self._save(
                result.masked_text, result, now=now,
                message_id=message_id, importance=importance,
            )

    def build_context(
        self, query: str, *, now: float, budget: int | None = None,
        strategy: str = "memweight", record: bool = True,
        weights: Weights | None = None,
    ) -> ContextResult:
        limit = self.config.token_budget if budget is None else budget
        query_vec = self.embedder.embed([query])[0]
        with self._lock:
            messages = self.store.list_messages()
            arguments = dict(
                query_vec=query_vec, memories=self.store.list_memories(),
                messages=messages, weights=load_weights(self.store) if weights is None else weights, now=now, budget=limit,
                max_items=self.config.max_items, min_relevance=self.config.min_relevance,
                last_n=self.config.last_n,
            )
            selection = select(strategy, **arguments)
            full = selection if strategy == "full_history" else select("full_history", **arguments)
            saved = max(0, full.tokens - selection.tokens)
            if record:
                used = [i.memory_id for i in selection.items if i.memory_id is not None]
                if used:
                    self.store.record_access(used, now=now)
                self.store.log_query(
                    now=now, strategy=strategy,
                    context_tokens=selection.tokens, full_tokens=full.tokens,
                )
        return ContextResult(selection, full.tokens, saved)

    def compare(
        self, query: str, *, now: float, budget: int | None = None,
        weights: Weights | None = None,
    ) -> dict[str, ContextResult]:
        with self._lock:
            return {
                name: self.build_context(
                    query, now=now, budget=budget, strategy=name, record=False,
                    weights=weights,
                )
                for name in STRATEGIES
            }

    def chat(self, message: str, *, now: float, budget: int | None = None) -> ChatResult:
        if not message.strip():
            raise ValueError("message must not be empty")
        result = scan(message.strip())
        masked = result.masked_text
        with self._lock:
            context = self.build_context(masked, now=now, budget=budget)
            message_id = self.store.add_message(
                "user", masked, now=now, quarantined=result.poisoned
            )
            texts = [masked] if result.poisoned else extract_facts(masked)
            saved = [self._save(t, result, now=now, message_id=message_id) for t in texts]
        if result.poisoned:
            return ChatResult(None, context, saved)
        # The model call can be slow, so it runs outside the lock.
        reply = generate_reply(context.selection.context, masked, self.config)
        if reply is not None:
            checked = scan(reply)
            reply = checked.masked_text
            with self._lock:
                self.store.add_message("assistant", reply, now=now, quarantined=checked.poisoned)
        return ChatResult(reply, context, saved)

    def run_forgetting(self, *, now: float, dry_run: bool = False) -> ForgetReport:
        report = ForgetReport([], [], [], dry_run)
        with self._lock:
            for memory in self.store.list_memories(status=None):
                decision = decide(memory, now)
                if decision.action == "delete":
                    report.deleted.append(memory.id)
                    if not dry_run:
                        self.store.delete_memory(memory.id)
                elif decision.action == "shorten" and decision.new_text is not None:
                    report.shortened.append(memory.id)
                    if not dry_run:
                        vector = self.embedder.embed([decision.new_text])[0]
                        self.store.update_text(memory.id, decision.new_text, vector)
                else:
                    report.kept.append(memory.id)
        return report

    def view(self, memory: Memory, *, now: float, relevance: float = 0.0) -> dict:
        """JSON-safe description of one memory."""
        f = features(memory, relevance, now)
        decision = decide(memory, now)
        data = {
            name: getattr(memory, name)
            for name in (
                "id", "text", "status", "importance", "access_count", "created_at",
                "last_accessed_at", "shortened", "pii_kinds", "poison_score", "reasons",
                "tokens",
            )
        }
        data.update(
            score=score(f, load_weights(self.store)), retention=decision.retention,
            action=decision.action, features=asdict(f),
        )
        return data

    def views(self, *, now: float, query: str | None = None) -> list[dict]:
        query_vec = self.embedder.embed([query])[0] if query else None
        with self._lock:
            memories = self.store.list_memories(status=None)
            return [
                self.view(
                    m, now=now,
                    relevance=0.0 if query_vec is None
                    else float(cosine_scores(query_vec, m.embedding[None, :])[0]),
                )
                for m in memories
            ]

    def release(self, memory_id: int) -> bool:
        with self._lock:
            if self.store.get_memory(memory_id) is None:
                return False
            self.store.set_status(memory_id, "active")
            return True

    def delete(self, memory_id: int) -> bool:
        """User-requested deletion: removes the memory and its text in the message log."""
        with self._lock:
            memory = self.store.get_memory(memory_id)
            if memory is None:
                return False
            self.store.delete_memory(memory_id)
            if memory.message_id is not None:
                self._scrub_message(memory.message_id, memory.text)
            return True

    def _scrub_message(self, message_id: int, fact: str) -> None:
        """Remove one deleted fact from a message; blank it if that cannot be done safely."""
        if any(m.message_id == message_id for m in self.store.list_memories(status=None)):
            target = " ".join(fact.split()).lower()
            for message in self.store.list_messages(include_quarantined=True):
                if message.id != message_id:
                    continue
                parts = [p.strip() for p in _SENTENCES.split(message.text) if p.strip()]
                # Containment, because forgetting may have shortened the memory.
                rest = [p for p in parts if target not in " ".join(p.split()).lower()]
                if len(rest) < len(parts):
                    self.store.set_message_text(message_id, " ".join(rest))
                    return
        self.store.blank_message(message_id)

    def stats(self) -> dict:
        with self._lock:
            memories = self.store.list_memories(status=None)
            totals = self.store.query_totals()
            return {
                "active": sum(m.status == "active" for m in memories),
                "quarantined": sum(m.status == "quarantined" for m in memories),
                "history_tokens": self.store.history_tokens(),
                **totals,
                "tokens_saved": max(0, totals["full_tokens"] - totals["context_tokens"]),
                **self.store.storage_bytes(),
            }

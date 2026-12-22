"""MemoryService: ties storage, security, scoring, forgetting and the LLM together."""
from __future__ import annotations

import re
import threading
from dataclasses import asdict, dataclass, replace

from memweight.config import Config
from memweight.context import STRATEGIES, Selection, select
from memweight.corrections import find_replaced, suggest_replaced
from memweight.embeddings import Embedder, cosine_scores
from memweight.explain import why
from memweight.forgetting import decide
from memweight.llm import generate_reply
from memweight.pair_model import load_model as load_pair_model
from memweight.poison_model import load_model
from memweight.scoring import Weights, estimate_importance, features, load_weights, score
from memweight.security import ScanResult, scan
from memweight.store import Memory, Store
from memweight.text import SENTENCES, content_words, normalise, sentences

_SELF = re.compile(r"\b(i|i'm|my|me|we|our|remember)\b", re.IGNORECASE)


@dataclass(frozen=True)
class AddResult:
    memory: Memory
    pii_kinds: list[str]
    quarantined: bool
    reasons: list[str]
    replaced: tuple[str, ...] = ()  # older facts this one took over from
    similar: tuple[tuple[int, str], ...] = ()  # (id, text) the user may mark as outdated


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
    for part in SENTENCES.split(message):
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
        replaced = () if result.poisoned else self._replace_older(memory)
        similar: tuple[tuple[int, str], ...] = ()
        if not result.poisoned and not replaced:
            older = [m for m in self.store.list_memories() if m.id != memory.id]
            similar = tuple(
                (m.id, m.text) for m in suggest_replaced(memory.text, memory.embedding, older))
        return AddResult(memory, kinds, result.poisoned, list(result.reasons), replaced, similar)

    def _replace_older(self, new: Memory) -> tuple[str, ...]:
        """Mark facts that `new` corrects as inactive and take their text out of the log."""
        others = [m for m in self.store.list_memories() if m.id != new.id
                  and m.created_at <= new.created_at]
        model = load_pair_model()
        old = find_replaced(new.text, new.embedding, others, learned=(
            model is not None and model["embedder"] == self.embedder.name))
        for memory in old:
            self.store.set_replaced_by(memory.id, new.id)
        self._scrub_history(old)
        return tuple(m.text for m in old)

    def _scan(self, text: str) -> ScanResult:
        # The classifier only understands the text model it was trained with.
        model = load_model()
        usable = model is not None and model["embedder"] == self.embedder.name
        return scan(text, self.embedder.embed if usable else None)

    def add_memory(
        self, text: str, *, now: float, importance: float | None = None, role: str = "user"
    ) -> AddResult:
        if not any(c.isprintable() and not c.isspace() for c in text):
            raise ValueError("text must not be empty")
        if importance is not None and not 0.0 <= importance <= 1.0:
            raise ValueError("importance must be in [0, 1]")
        result = self._scan(text.strip())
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
        result = self._scan(message.strip())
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
            # Shown to the user but never stored: a stored reply could repeat a fact
            # that the user later asks us to forget.
            reply = scan(reply).masked_text
        return ChatResult(reply, context, saved)

    def run_forgetting(self, *, now: float, dry_run: bool = False) -> ForgetReport:
        report = ForgetReport([], [], [], dry_run)
        with self._lock:
            doomed: list[Memory] = []
            for memory in self.store.list_memories(status=None):
                decision = decide(memory, now)
                if decision.action == "delete":
                    report.deleted.append(memory.id)
                    doomed.append(memory)
                elif decision.action == "shorten" and decision.new_text is not None:
                    report.shortened.append(memory.id)
                    if not dry_run:
                        vector = self.embedder.embed([decision.new_text])[0]
                        self.store.update_text(memory.id, decision.new_text, vector)
                else:
                    report.kept.append(memory.id)
            if doomed and not dry_run:
                removed = set(self._forget(doomed))
                extra = removed - set(report.deleted)
                report.deleted.extend(sorted(extra))
                report.kept[:] = [i for i in report.kept if i not in removed]
                report.shortened[:] = [i for i in report.shortened if i not in removed]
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
                "tokens", "replaced_by",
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
        """Undo a hold-back or a replacement."""
        with self._lock:
            memory = self.store.get_memory(memory_id)
            if memory is None:
                return False
            if memory.status == "superseded":
                self.store.set_replaced_by(memory_id, None)
                self.store.add_message("user", memory.text, now=memory.created_at)
                return True
            self.store.set_status(memory_id, "active")
            return True

    def delete(self, memory_id: int) -> bool:
        """User-requested forgetting: the fact, its older versions, copies and history text."""
        with self._lock:
            memory = self.store.get_memory(memory_id)
            if memory is None:
                return False
            self._forget([memory])
            return True

    def correct(self, memory_id: int, text: str, *, now: float) -> AddResult | None:
        """The user says `text` is the new version of a memory in use. None otherwise."""
        with self._lock:
            old = self.store.get_memory(memory_id)
            # Held-back text must stay held back: replacing and restoring it would free it.
            if old is None or old.status != "active":
                return None
            result = self.add_memory(text, now=now)
            # Suspicious text never takes the place of a fact.
            if result.quarantined or normalise(result.memory.text) == normalise(old.text):
                return result
            current = self.store.get_memory(memory_id)
            if current is None or current.status == "superseded":
                return result
            self.store.set_replaced_by(old.id, result.memory.id)
            self._scrub_history([current])
            return replace(result, replaced=(*result.replaced, old.text))

    def mark_replaced(self, old_id: int, new_id: int) -> bool:
        """The user confirms that memory `new_id` makes `old_id` out of date."""
        with self._lock:
            old, new = self.store.get_memory(old_id), self.store.get_memory(new_id)
            if (old is None or new is None or old_id == new_id
                    or old.status != "active" or new.status != "active"):
                return False
            self.store.set_replaced_by(old_id, new_id)
            self._scrub_history([old])
            return True

    def explain(self, strategy: str, memory_id: int | None, relevance: float, *, now: float) -> str:
        memory = None if memory_id is None else self.store.get_memory(memory_id)
        return why(strategy, memory, relevance, load_weights(self.store), now)

    def _forget(self, targets: list[Memory]) -> list[int]:
        """Erase memories everywhere. Returns every id removed (versions and copies too)."""
        everything = {m.id: m for m in self.store.list_memories(status=None)}
        doomed = {m.id: m for m in targets}
        copies = {normalise(m.text) for m in targets}
        while True:
            more = [
                m for m in everything.values() if m.id not in doomed
                and (m.replaced_by in doomed or normalise(m.text) in copies)
            ]
            if not more:
                break
            doomed.update((m.id, m) for m in more)
        for memory_id in doomed:
            self.store.delete_memory(memory_id)
        self._scrub_history(list(doomed.values()))
        return list(doomed)

    def _scrub_history(self, gone: list[Memory]) -> None:
        """Remove every trace of these facts from the chat log.

        A sentence goes if it repeats a fact, or uses a word that only the gone facts
        used. Losing a little extra history is safer than keeping a forgotten fact.
        """
        if not gone:
            return
        gone_ids = {m.id for m in gone}
        live = [
            m for m in self.store.list_memories(status=None)
            if m.status != "superseded" and m.id not in gone_ids
        ]
        live_words = {word for m in live for word in content_words(m.text)}
        live_texts = [normalise(m.text) for m in live]
        facts = [(normalise(m.text), content_words(m.text)) for m in gone]
        only_gone = {word for _, words in facts for word in words} - live_words

        def leaks(sentence: str) -> bool:
            plain = normalise(sentence)
            words = content_words(sentence)
            if words & only_gone:
                return True
            if any(plain and (plain in text or text in plain) for text in live_texts):
                return False  # still backs a memory the user keeps
            return any(
                fact in plain or (len(wanted) >= 2 and wanted <= words)
                for fact, wanted in facts
            )

        sources = {m.message_id for m in gone}
        for message in self.store.list_messages(include_quarantined=True):
            if not message.text:
                continue
            # Replies written by the model may rephrase anything, so none are kept.
            if message.role != "user":
                self.store.blank_message(message.id)
                continue
            parts = sentences(message.text)
            kept = [part for part in parts if not leaks(part)]
            if len(kept) == len(parts) and message.id in sources:
                # The fact cannot be located (for example it was edited): keep only
                # the sentences that still back a memory.
                kept = [
                    part for part in parts
                    if any(normalise(part) in text or text in normalise(part) for text in live_texts)
                ]
            if len(kept) < len(parts):
                self.store.set_message_text(message.id, " ".join(kept))

    def stats(self) -> dict:
        with self._lock:
            memories = self.store.list_memories(status=None)
            totals = self.store.query_totals()
            return {
                "active": sum(m.status == "active" for m in memories),
                "quarantined": sum(m.status == "quarantined" for m in memories),
                "replaced": sum(m.status == "superseded" for m in memories),
                "history_tokens": self.store.history_tokens(),
                **totals,
                "tokens_saved": max(0, totals["full_tokens"] - totals["context_tokens"]),
                **self.store.storage_bytes(),
            }

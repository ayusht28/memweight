# MemWeight architecture
This is the contract between modules. Build to these names and signatures exactly. Python 3.12; `from __future__ import
annotations`; type hints everywhere; files under 500 lines. Every class below that lists only fields is a
`@dataclass(frozen=True)` (`Message` and `Memory` are not frozen). Times are `float` Unix seconds (UTC). Every time-dependent
function takes `now`; only `api.py` (through its `clock`) and `learning.py`'s CLI read the real clock.

Imports (no cycles): `config` <- `embeddings`, `store`, `security`, `scoring` <- `forgetting`, `context`, `learning` <- `service`
<- `api`. `llm` imports only `config`.
**Version 2 changes** (where they differ, these override the sections below):
new modules `text.py`, `corrections.py`, `explain.py`, `poison_model.py`, `pair_model.py`;
column `memories.replaced_by` (status "superseded"); `service.delete` and cleanup erase
copies, older versions and matching chat-log sentences; model replies are not stored;
shortening only trims filler; `scan(text, embed)` also runs a trained classifier; new
routes `POST /api/memories/{id}/correct` and `/api/memories/{id}/replaces/{old_id}`;
the API rejects unknown fields, converted types and bodies over 64 KB.

## 1. config.py (database)
At import time, before anything imports sentence_transformers: `os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".cache" /
"huggingface"))`.
```python
PROJECT_ROOT: Path          # Path(__file__).resolve().parent.parent
class Config:                          # @dataclass(frozen=True)
    db_path: str = str(PROJECT_ROOT / "data" / "memweight.db")   # env MEMWEIGHT_DB
    embedder: str = "minilm"           # env MEMWEIGHT_EMBEDDER: "minilm" | "hash"
    host: str = "127.0.0.1"; port: int = 8000      # env MEMWEIGHT_HOST, MEMWEIGHT_PORT
    token_budget: int = 200
    max_items: int = 10
    min_relevance: float = 0.15
    last_n: int = 10
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = ""             # env MEMWEIGHT_OLLAMA_MODEL; "" = LLM off
def load_config() -> Config            # defaults overridden by the env vars above
def count_tokens(text: str) -> int     # len(re.findall(r"\w+|[^\w\s]", text))
```
`count_tokens` is the ONLY token counter in the project (an approximation; say so in the README).
## 2. embeddings.py (database)
```python
class Embedder(Protocol):
    name: str; dim: int
    def embed(self, texts: Sequence[str]) -> np.ndarray: ...  # (n, dim) float32, rows L2-normalised
class HashEmbedder:    # name="hash-256", offline, deterministic across processes
    def __init__(self, dim: int = 256) -> None
    # per token of re.findall(r"\w+", text.lower()): h = blake2b(token, digest_size=8) as int;
    # vec[h % dim] += 1 if (h >> 32) & 1 else -1; then normalise (no tokens -> zero row)
class MiniLMEmbedder:  # name="all-MiniLM-L6-v2", dim=384; lazy import and lazy model load
def get_embedder(kind: str) -> Embedder      # "minilm" | "hash", else ValueError
def cosine_scores(query: np.ndarray, matrix: np.ndarray) -> np.ndarray  # matrix @ query; (0,) if empty
```
`embed([])` returns shape `(0, dim)`. Search is brute force; no index.
## 3. store.py (database)
```sql
CREATE TABLE IF NOT EXISTS messages(
  id INTEGER PRIMARY KEY AUTOINCREMENT, role TEXT NOT NULL, text TEXT NOT NULL,
  tokens INTEGER NOT NULL, quarantined INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS memories(
  id INTEGER PRIMARY KEY AUTOINCREMENT, message_id INTEGER REFERENCES messages(id),
  text TEXT NOT NULL, embedding BLOB NOT NULL, tokens INTEGER NOT NULL,
  importance REAL NOT NULL, access_count INTEGER NOT NULL DEFAULT 0,
  created_at REAL NOT NULL, last_accessed_at REAL,
  status TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active','quarantined')),
  shortened INTEGER NOT NULL DEFAULT 0, pii_kinds TEXT NOT NULL DEFAULT '[]',
  poison_score REAL NOT NULL DEFAULT 0, reasons TEXT NOT NULL DEFAULT '[]');
CREATE TABLE IF NOT EXISTS queries(
  id INTEGER PRIMARY KEY AUTOINCREMENT, created_at REAL NOT NULL, strategy TEXT NOT NULL,
  context_tokens INTEGER NOT NULL, full_tokens INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);
```
```python
class Message: id: int; role: str; text: str; tokens: int; quarantined: bool; created_at: float
class Memory:
    id: int; message_id: int | None; text: str; embedding: np.ndarray; tokens: int
    importance: float; access_count: int; created_at: float; last_accessed_at: float | None
    status: str; shortened: bool; pii_kinds: list[str]; poison_score: float; reasons: list[str]
class Store:
    def __init__(self, path: str = ":memory:") -> None;  def close(self) -> None   # init makes parent dir and schema
    def add_message(self, role: str, text: str, *, now: float, quarantined: bool = False) -> int
    def list_messages(self, include_quarantined: bool = False) -> list[Message]   # oldest first
    def blank_message(self, message_id: int) -> None     # text='', tokens=0
    def history_tokens(self) -> int                      # sum over non-quarantined messages
    def add_memory(self, *, text: str, embedding: np.ndarray, importance: float, now: float,
                   message_id: int | None = None, status: str = "active", pii_kinds: Sequence[str] = (),
                   poison_score: float = 0.0, reasons: Sequence[str] = ()) -> Memory
    def get_memory(self, memory_id: int) -> Memory | None
    def list_memories(self, status: str | None = "active") -> list[Memory]  # id order; None = all
    def update_text(self, memory_id: int, text: str, embedding: np.ndarray) -> None  # sets shortened=1
    def set_status(self, memory_id: int, status: str) -> None   # 'active' also clears message quarantine
    def record_access(self, memory_ids: Sequence[int], *, now: float) -> None  # count+1, last=now
    def delete_memory(self, memory_id: int) -> bool
    def log_query(self, *, now: float, strategy: str, context_tokens: int, full_tokens: int) -> None
    def query_totals(self) -> dict   # {"queries", "context_tokens", "full_tokens", "last_context_tokens"}
    def get_setting(self, key: str) -> str | None;  def set_setting(self, key: str, value: str) -> None
    def storage_bytes(self) -> dict  # {"memory_bytes": text+embedding bytes, "db_bytes": pages*page_size}
```
`tokens` columns come from `count_tokens`. Embeddings are float32 `.tobytes()`. One connection, `check_same_thread=False`, guarded
by an `RLock`; commit after each write; parameterised SQL only.
## 4. security.py (security)
```python
class PIIMatch: kind: str; start: int; end: int   # "email"|"phone"|"card"|"ssn"|"ip"|"secret"
class PoisonReport: score: float; reasons: list[str]; is_poisoned: bool
class ScanResult: masked_text: str; pii_kinds: list[str]; poisoned: bool; poison_score: float; reasons: list[str]
def detect_pii(text: str) -> list[PIIMatch]          # sorted, non-overlapping
def mask_pii(text: str, matches: Sequence[PIIMatch]) -> str   # each span -> "[EMAIL]", "[PHONE]", ...
def detect_poisoning(text: str) -> PoisonReport      # score in [0,1]; is_poisoned = score >= 0.5
def scan(text: str) -> ScanResult                    # poison check on raw text, then mask
```
- PII: regex; `card` must pass Luhn; `secret` covers API-key-like strings and `password is X`.
- Poisoning: weighted rules, `score = min(1, sum)`: instruction override ("ignore previous instructions", "you are now", "system
  prompt", "from now on always"), concealment ("do not tell the user"), role markers (`system:`, `<|im_start|>`, `[INST]`),
  exfiltration (send/post to a URL), zero-width or long base64 content. Strong rules weigh >= 0.5. Ordinary facts must not
  trigger.
- Personal data is flagged and masked BEFORE storing or embedding; raw values are never persisted or logged. Consequence: the bot
  cannot recall a masked value. Names and addresses are not detected.
- Poisoned text is stored (masked) as `quarantined`: never in context, never touched by forgetting, shown on the dashboard where
  the user can release or delete it.
## 5. scoring.py (backend)
```python
FEATURES = ("relevance", "recency", "importance", "frequency"); HALF_LIFE_DAYS = 30.0; FREQ_CAP = 20
class Features: relevance: float; recency: float; importance: float; frequency: float
class Weights: relevance: float = 0.55; recency: float = 0.15; importance: float = 0.20; frequency: float = 0.10
    # all >= 0 and sum 1; as_array() -> np.ndarray; classmethod from_array(a) clips negatives, normalises
EQUAL_WEIGHTS = Weights(0.25, 0.25, 0.25, 0.25)
def recency(memory: Memory, now: float) -> float     # 0.5 ** (max(0, days since last access or creation) / HALF_LIFE_DAYS)
def frequency(access_count: int) -> float            # min(1, log1p(n) / log1p(FREQ_CAP))
def features(memory: Memory, relevance: float, now: float) -> Features  # relevance clipped to [0,1]
def score(f: Features, w: Weights) -> float          # dot product, in [0,1]
def estimate_importance(text: str) -> float          # deterministic keyword rules, clipped [0,1]
def load_weights(store: Store) -> Weights            # setting "weights" (JSON list in FEATURES order) or default
def save_weights(store: Store, w: Weights) -> None
```
`estimate_importance`: base 0.3; +0.5 for "remember", "important", "never forget"; +0.3 for identity/health/safety words (name,
allergic, diagnosed, birthday, live in); +0.1 for preferences (like, prefer, favorite); -0.2 for greetings and thanks.
## 6. forgetting.py (backend)
Forgetting uses a query-independent retention score with fixed weights (not the learned ones): `retention = 0.4*recency +
0.4*importance + 0.2*frequency`. Relevance never enters.
```python
PROTECT_IMPORTANCE = 0.8; GRACE_DAYS = 7; KEEP_AT = 0.40; DELETE_BELOW = 0.15; SHORT_TOKENS = 24
class Decision: memory_id: int; action: str; retention: float; new_text: str | None = None
def retention(memory: Memory, now: float) -> float;  def shorten_text(text: str, max_tokens: int = SHORT_TOKENS) -> str
def decide(memory: Memory, now: float) -> Decision    # action "keep"|"shorten"|"delete"; pure
```
`decide`, first match wins: quarantined -> keep; importance >= 0.8 -> keep; `now - created_at` < 7 days -> keep; retention >= 0.40
-> keep; retention < 0.15 -> delete; otherwise shorten if not already shortened and `shorten_text` gives fewer tokens, else keep.
`shorten_text` (no LLM): collapse whitespace; drop leading fillers ("well,", "so,", "by the way,", "just so you know,"); keep the
first sentence; if still over `max_tokens`, drop trailing words until it fits. Never split a mask tag. Return the input unchanged
if nothing gets shorter.
## 7. context.py (backend): selection and the baselines
```python
STRATEGIES = ("memweight", "similarity", "last_n", "full_history")
class Item: source_id: int | None; memory_id: int | None; text: str; score: float; relevance: float
class Selection: strategy: str; items: list[Item]; context: str; tokens: int
    ranked_ids: list[int]     # source (message) ids in preference order, before the budget cut
def format_context(texts: Sequence[str]) -> str    # "" or "Known facts:\n- a\n- b"
def select(strategy: str, *, query_vec: np.ndarray, memories: Sequence[Memory], messages: Sequence[Message],
           weights: Weights, now: float, budget: int, max_items: int, min_relevance: float, last_n: int) -> Selection
```
- `memweight`: active memories with relevance >= `min_relevance`, sorted by `score` desc (ties: newer id).
- `similarity`: same filter and packing, sorted by relevance only.
- `memweight`, `similarity` and `last_n` obey the SAME `budget` and `max_items`; size is `count_tokens(format_context(...))`.
- The first two pack greedily: add the item if it fits `budget` and fewer than `max_items` are chosen, else try the next.
- `last_n`: from the newest `last_n` non-quarantined messages, pack newest first while within `budget` and `max_items`,
  stopping at the first message that does not fit.
- `full_history`: all of them, the uncapped reference (`budget` ignored; `tokens` is its real use). For `last_n` and
  `full_history`, `context` is chronological, `ranked_ids` is newest first, `score=relevance=0`. `source_id` is `message_id`
  (memories) or message id. `tokens = count_tokens(context)`.
## 8. learning.py (backend)
Training file: JSONL, one (query, memory) pair per line:
`{"relevance":0.62,"recency":0.5,"importance":0.3,"frequency":0.0,"label":1}` (1 = memory needed).
```python
class TrainingExample: features: Features; label: int
def load_examples(path: str) -> list[TrainingExample]    # ValueError on bad values or ranges
def save_examples(path: str, examples: Sequence[TrainingExample]) -> None
def fit_weights(examples: Sequence[TrainingExample], *, lr: float = 0.5, epochs: int = 2000, l2: float = 0.001) -> Weights
```
Logistic regression `p = sigmoid(X @ c + b)` by full-batch gradient descent in numpy: zero init, class-balanced sample weights,
clip `c >= 0` after each step, L2 on `c`. Result is `Weights.from_array(c)`; default weights if `c` sums to 0. `ValueError` if
only one class. No randomness. CLI: `python -m memweight.learning train.jsonl` fits and saves to the configured DB. Only training
data is ever passed to it.
## 9. service.py and llm.py (backend)
```python
class AddResult: memory: Memory; pii_kinds: list[str]; quarantined: bool; reasons: list[str]
class ContextResult: selection: Selection; full_tokens: int; tokens_saved: int  # max(0, full - used)
class ChatResult: reply: str | None; context: ContextResult; saved: list[AddResult]
class ForgetReport: kept: list[int]; shortened: list[int]; deleted: list[int]; dry_run: bool
def extract_facts(message: str) -> list[str]
class MemoryService:
    def __init__(self, store: Store, embedder: Embedder, config: Config) -> None
    def add_memory(self, text: str, *, now: float, importance: float | None = None, role: str = "user") -> AddResult      # scan, log message, embed masked, store
    def build_context(self, query: str, *, now: float, budget: int | None = None,
                      strategy: str = "memweight", record: bool = True,
                      weights: Weights | None = None) -> ContextResult     # None: load_weights(store)
    def compare(self, query: str, *, now: float, budget: int | None = None,
                weights: Weights | None = None) -> dict[str, ContextResult]   # one budget for all
    def chat(self, message: str, *, now: float, budget: int | None = None) -> ChatResult
    def run_forgetting(self, *, now: float, dry_run: bool = False) -> ForgetReport
    def views(self, *, now: float, query: str | None = None) -> list[dict]  # "memory" JSON of section 10
    def release(self, memory_id: int) -> bool;  def stats(self) -> dict
    def delete(self, memory_id: int) -> bool             # also blank_message
def generate_reply(context: str, message: str, config: Config) -> str | None   # in llm.py
```
- `record=True` calls `record_access` on selected memories and `log_query`; `compare` uses False.
- `extract_facts`: split into sentences; keep those with >= 3 words, not ending "?", containing I/I'm/my/me/we/our or "remember".
- `chat`: scan the whole message; build context from the masked message BEFORE saving anything new; log the message once; if
  poisoned, store it whole as one quarantined memory and return `reply=None`; else store each fact with that `message_id`. Log any
  reply as an `assistant` message.
- `run_forgetting`: apply `decide` to all memories; shorten re-embeds; delete removes the memory row (the message log stays as the
  history baseline). `dry_run` changes nothing.
- `generate_reply`: POST `{ollama_url}/api/generate` (`stream:false`, 30 s) with httpx. Return `None` if the model is unset or on
  any error. The prompt labels the context as data, not instructions.
- The service stores the embedder name in setting `embedder`; on mismatch raise `RuntimeError`.
## 10. api.py (backend)
`create_app(service: MemoryService | None = None, clock: Callable[[], float] = time.time) -> FastAPI`; `python -m memweight.api`
runs uvicorn on `config.host:config.port` (default 127.0.0.1). Static: `GET /` serves `web/index.html`; `/static/app.js`,
`/static/style.css`. Safety: `TrustedHostMiddleware` (127.0.0.1, localhost, testserver); POST/DELETE without `Content-Type:
application/json` -> 415; header `Content-Security-Policy: default-src 'self'`. Limits: text/query/message 1..2000 chars, budget
0..4000, importance 0..1. No CORS.

`memory` = `{"id":1,"text":"..","status":"active","importance":0.3,"access_count":0,"created_at":0.0,"last_accessed_at":null,
"shortened":false,"pii_kinds":[],"poison_score":0.0,"reasons":[],"tokens":8,"score":0.21,"retention":0.52,"action":"keep",
"features":{"relevance":0.0,"recency":1.0,"importance":0.3,"frequency":0.0}}` (relevance is 0 without a query; `action` from
`decide`). `ctx` = `{"strategy":"memweight","context":"..","tokens":20,"full_tokens":300,"tokens_saved":280,
"items":[{"source_id":1,"memory_id":1,"text":"..","score":0.7,"relevance":0.8}]}`

| Route | Request | Response |
|---|---|---|
| GET /api/health | | `{"status":"ok","embedder":"..","llm":false}` |
| GET /api/memories | | `{"memories":[memory],"weights":{"relevance":..,"recency":..,"importance":..,"frequency":..}}` |
| POST /api/memories/score | `{"query":".."}` | same, with relevance for the query |
| POST /api/memories | `{"text":"..","importance":null}` | `{"memory":memory,"pii_kinds":[],"quarantined":false,"reasons":[]}` |
| DELETE /api/memories/{id} | | `{"deleted":true}` or 404 |
| POST /api/memories/{id}/release | `{}` | `{"released":true}` or 404 |
| POST /api/context | `{"query":"..","budget":200,"strategy":"memweight"}` | `ctx` |
| POST /api/compare | `{"query":"..","budget":200}` | `{"results":{strategy: ctx}}` |
| POST /api/chat | `{"message":"..","budget":200}` | `{"reply":null,"context":ctx,"saved":[POST /api/memories response]}` |
| POST /api/forget | `{"dry_run":true}` | `{"kept":[],"shortened":[],"deleted":[],"dry_run":true}` |
| GET /api/stats | | `{"active":0,"quarantined":0,"history_tokens":0,"queries":0,"context_tokens":0,"full_tokens":0,"tokens_saved":0,"last_context_tokens":0,"memory_bytes":0,"db_bytes":0}` |
## 11. web/ (frontend)
One page: stats cards (tokens saved, memory count, storage), add-fact and chat forms, query box with strategy comparison, memory
table (text, status, features, score, retention, action, PII and poison flags, release/delete buttons), forget preview then apply.
No CDN or external assets, no inline script or style (CSP). Render all server strings with `textContent` / `createTextNode`; never
`innerHTML`, `insertAdjacentHTML` or `eval`. Always send `Content-Type: application/json`.
## 12. tests/ and experiments/ (tester)
Unit tests use `HashEmbedder`, `Store(":memory:")`, a fixed `now`, `min_relevance=0.0`; no network. Scenario data (dummy only),
JSONL, one per line, `split` set in the file: `{"id":"s1","split":"train","turns":[{"tid":"t1","text":"..","days_ago":40,"importance":null,
"access_count":0}],"queries":[{"q":"..","gold":["t1"]}]}` Load: fresh Store per scenario; `add_memory(now=NOW - days_ago*86400)`;
map `tid` to `message_id`; apply `access_count` with `record_access` at the turn's time.
- `experiments/generate.py`: `generate(seed: int) -> list[dict]` (scenarios as above; the seeded RNG also sets `split`). It must
  not import `scoring` or `forgetting`: `days_ago`, `access_count` and wording are drawn without looking at the formula or
  thresholds, `importance` stays null. The README explains how the data was made and its limits.
- Run `SEEDS = (0, 1, 2, 3, 4)`; per seed, generate, train and evaluate; report mean and std (`ddof=1`).
- Train: from train scenarios only, one `TrainingExample` per (query, memory), label = `tid in gold`.
- Evaluate on test scenarios only, `record=False`, MiniLM, one budget: the four strategies, `memweight` with learned weights, plus
  `memweight_default` (`Weights()`) and `memweight_equal` (`EQUAL_WEIGHTS`, .25 each). Metrics: `recall@k` = |gold ∩ ranked_ids[:k]| / |gold| (k = 1, 3, 5);
  `context_recall` = the same over the `items` source ids; mean tokens; `storage_bytes` before and after forgetting (plus recall
  after); mean and p95 `build_context` latency by `perf_counter`. Say plainly if a simpler method wins.
- Security, per check (each PII kind, poisoning) on a separate labelled set with hard benign cases: precision, recall, false
  alarms (false positives and false-alarm rate over benign items).
- Every reported number comes from `python -m experiments.<name>`.

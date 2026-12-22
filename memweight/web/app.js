"use strict";

// All server strings are untrusted: they are only ever set through textContent.

const $ = (id) => document.getElementById(id);

const STRATEGY_NAMES = {
  memweight: "MemWeight (weighted score)",
  similarity: "Similarity only",
  last_n: "Last few messages",
  full_history: "Full history (no limit)",
};
const FEATURE_NAMES = {
  relevance: "Relevance to question",
  recency: "How recent",
  importance: "Importance",
  frequency: "How often used",
};
const ACTION_NAMES = { keep: "Keep", shorten: "Shorten", delete: "Delete" };

let llmOn = false;
let activeQuery = "";
let memories = [];
let loadNumber = 0;

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function num(value) {
  return Number(value).toFixed(2);
}

function count(value) {
  return Number(value).toLocaleString();
}

function bytes(value) {
  if (value < 1024) return `${value} B`;
  if (value < 1024 * 1024) return `${(value / 1024).toFixed(1)} KB`;
  return `${(value / (1024 * 1024)).toFixed(1)} MB`;
}

function showError(text) {
  const box = $("message");
  box.textContent = text;
  box.hidden = !text;
  if (text) box.scrollIntoView({ block: "nearest" });
}

async function api(path, method = "GET", body = undefined) {
  const options = { method };
  if (method !== "GET") {
    options.headers = { "Content-Type": "application/json" };
    options.body = JSON.stringify(body || {});
  }
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("Cannot reach the MemWeight server.");
  }
  let data = null;
  try {
    data = await response.json();
  } catch {
    // A failed request may have no JSON body; the status is reported below.
  }
  if (!response.ok || data === null) {
    let detail = data && data.detail;
    if (Array.isArray(detail)) detail = detail.map((d) => d.msg).join("; ");
    throw new Error(detail ? `Request failed: ${detail}` : `Request failed (${response.status}).`);
  }
  return data;
}

// Run one user action: disable its button, show any error.
async function run(button, action) {
  if (button) button.disabled = true;
  showError("");
  try {
    await action();
  } catch (error) {
    showError(error.message);
  } finally {
    if (button) button.disabled = false;
  }
}

function budgetValue(id) {
  const value = $(id).value;
  return value === "" ? null : Number(value);
}

function renderStats(stats) {
  const cards = [
    ["Tokens saved", count(stats.tokens_saved)],
    ["Questions answered", count(stats.queries)],
    ["Active memories", count(stats.active)],
    ["Held back as suspicious", count(stats.quarantined)],
    ["Tokens in full history", count(stats.history_tokens)],
    ["Tokens sent last time", count(stats.last_context_tokens)],
    ["Memory storage", bytes(stats.memory_bytes)],
    ["Database size", bytes(stats.db_bytes)],
  ];
  $("stats").replaceChildren(...cards.map(([label, value]) => {
    const card = el("div");
    card.append(el("dt", label), el("dd", value));
    return card;
  }));
}

function cell(label, ...children) {
  const td = el("td");
  td.dataset.label = label;
  td.append(...children);
  return td;
}

function actionButton(label, className, action) {
  const button = el("button", label, className);
  button.type = "button";
  button.addEventListener("click", () => run(button, action));
  return button;
}

function memoryRow(memory) {
  const quarantined = memory.status === "quarantined";
  const row = el("tr", undefined, quarantined ? "quarantined" : "");

  const flags = el("div");
  if (quarantined) flags.append(el("span", "Held back: not sent to the chatbot", "flag"));
  if (memory.pii_kinds.length) {
    flags.append(el("span", `Personal data hidden: ${memory.pii_kinds.join(", ")}`, "flag"));
  }
  if (memory.poison_score > 0) {
    const why = memory.reasons.length ? ` (${memory.reasons.join("; ")})` : "";
    flags.append(el("span", `Suspicious text, risk ${num(memory.poison_score)}${why}`, "flag"));
  }
  if (memory.shortened) flags.append(el("span", "Shortened", "flag"));
  const used = `${count(memory.tokens)} tokens, used ${count(memory.access_count)} times`;

  const list = el("ul");
  for (const [key, label] of Object.entries(FEATURE_NAMES)) {
    const known = key !== "relevance" || activeQuery;
    list.append(el("li", `${label}: ${known ? num(memory.features[key]) : "-"}`));
  }

  const buttons = el("div", undefined, "buttons");
  if (quarantined) {
    buttons.append(actionButton("Release", "", async () => {
      if (!window.confirm("Allow this text to be sent to the chatbot? Only do this if you trust it.")) return;
      await api(`/api/memories/${encodeURIComponent(memory.id)}/release`, "POST");
      await refresh();
    }));
  }
  buttons.append(actionButton("Delete", "danger", async () => {
    if (!window.confirm("Delete this memory and its original message? This cannot be undone.")) return;
    await api(`/api/memories/${encodeURIComponent(memory.id)}`, "DELETE");
    await refresh();
  }));

  row.append(
    cell("Memory", el("div", memory.text), el("div", used, "muted"), flags),
    cell("What goes into the score", list),
    cell("Score", num(memory.score)),
    cell("Keep strength", num(memory.retention)),
    cell("Next cleanup", ACTION_NAMES[memory.action] || memory.action),
    cell("Options", buttons),
  );
  return row;
}

async function loadMemories() {
  const number = ++loadNumber;
  const suffix = activeQuery ? `?query=${encodeURIComponent(activeQuery)}` : "";
  const data = await api(`/api/memories${suffix}`);
  if (number !== loadNumber) return; // a newer load has started
  memories = data.memories.slice().sort((a, b) => b.score - a.score);
  $("memory-rows").replaceChildren(...memories.map(memoryRow));
  $("memory-table").hidden = memories.length === 0;
  $("empty").hidden = memories.length > 0;
  const weights = Object.entries(FEATURE_NAMES)
    .map(([key, label]) => `${label.toLowerCase()} ${num(data.weights[key])}`);
  $("weights").textContent = `Score weights: ${weights.join(", ")}.`;
  $("relevance-note").textContent = activeQuery
    ? `Relevance and score are for the question: ${activeQuery}`
    : "Ask a question above to see relevance. Without one, relevance counts as zero.";
}

async function loadStats() {
  renderStats(await api("/api/stats"));
}

function resetForget(text) {
  $("forget-apply").disabled = true;
  $("forget-result").replaceChildren(...(text ? [el("p", text)] : []));
}

// Call after anything that changes stored data: an old cleanup preview is then stale.
async function refresh() {
  resetForget("");
  await Promise.all([loadMemories(), loadStats()]);
}

function savedText(saved) {
  const notes = [saved.quarantined
    ? `Held back as suspicious: ${saved.reasons.join("; ")}.`
    : `Saved: ${saved.memory.text}`];
  if (saved.pii_kinds.length) notes.push(`Personal data was hidden (${saved.pii_kinds.join(", ")}).`);
  return notes.join(" ");
}

function contextBlock(result) {
  if (!result.context) return el("p", "Nothing from memory was selected.", "muted");
  return el("pre", result.context);
}

function compareCard(name, result) {
  const card = el("article");
  card.append(
    el("h3", STRATEGY_NAMES[name] || name),
    el("div", `${count(result.tokens)} tokens sent, ${count(result.tokens_saved)} saved`),
    el("div", `${count(result.items.length)} items`, "muted"),
    contextBlock(result),
  );
  return card;
}

$("add-form").addEventListener("submit", (event) => {
  event.preventDefault();
  run(event.submitter, async () => {
    $("add-result").textContent = "";
    const importance = $("add-importance").value;
    const saved = await api("/api/memories", "POST", {
      text: $("add-text").value,
      importance: importance === "" ? null : Number(importance),
    });
    $("add-result").textContent = savedText(saved);
    $("add-form").reset();
    await refresh();
  });
});

$("chat-form").addEventListener("submit", (event) => {
  event.preventDefault();
  run(event.submitter, async () => {
    $("chat-result").replaceChildren(el("p", "Working...", "muted"));
    let data;
    try {
      data = await api("/api/chat", "POST", {
        message: $("chat-text").value,
        budget: budgetValue("chat-budget"),
      });
    } catch (error) {
      $("chat-result").replaceChildren();
      throw error;
    }
    let reply;
    if (data.reply !== null) reply = el("pre", data.reply);
    else if (data.saved.some((s) => s.quarantined)) reply = el("p", "No reply: the message looks suspicious and was held back.");
    else if (!llmOn) reply = el("p", "No reply: no language model is turned on. Memory still works.");
    else reply = el("p", "No reply: the language model did not answer.");
    const saved = data.saved.length
      ? data.saved.map((s) => el("p", savedText(s)))
      : [el("p", "No new facts were saved from this message.", "muted")];
    const sent = `Memory sent with this message: ${count(data.context.tokens)} tokens, ${count(data.context.tokens_saved)} saved.`;
    $("chat-result").replaceChildren(
      el("h3", "Reply"), reply, el("p", sent), contextBlock(data.context), ...saved,
    );
    $("chat-text").value = "";
    await refresh();
  });
});

$("query-form").addEventListener("submit", (event) => {
  event.preventDefault();
  run(event.submitter, async () => {
    const query = $("query-text").value.trim();
    if (!query) return;
    $("compare").replaceChildren();
    const data = await api("/api/compare", "POST", { query, budget: budgetValue("query-budget") });
    $("compare").replaceChildren(
      ...Object.entries(data.results).map(([name, result]) => compareCard(name, result)),
    );
    activeQuery = query;
    await loadMemories();
  });
});

$("query-clear").addEventListener("click", (event) => {
  run(event.currentTarget, async () => {
    $("query-form").reset();
    $("compare").replaceChildren();
    activeQuery = "";
    await loadMemories();
  });
});

function forgetList(title, ids) {
  const box = el("div");
  box.append(el("h3", `${title}: ${count(ids.length)}`));
  const list = el("ul");
  for (const id of ids) {
    const memory = memories.find((m) => m.id === id);
    list.append(el("li", memory ? memory.text : `Memory ${id}`));
  }
  box.append(list);
  return box;
}

$("forget-preview").addEventListener("click", (event) => {
  run(event.currentTarget, async () => {
    resetForget("");
    await loadMemories();
    const report = await api("/api/forget", "POST", { dry_run: true });
    $("forget-result").replaceChildren(
      forgetList("Would be shortened", report.shortened),
      forgetList("Would be deleted", report.deleted),
      el("p", `Would stay as they are: ${count(report.kept.length)}`),
    );
    $("forget-apply").disabled = report.shortened.length + report.deleted.length === 0;
  });
});

$("forget-apply").addEventListener("click", async (event) => {
  const button = event.currentTarget;
  if (!window.confirm("Apply the cleanup? Shortened and deleted memories cannot be restored.")) return;
  button.disabled = true;
  showError("");
  try {
    const report = await api("/api/forget", "POST", { dry_run: false });
    await Promise.all([loadMemories(), loadStats()]);
    resetForget(`Done. Shortened ${count(report.shortened.length)}, deleted ${count(report.deleted.length)}.`);
  } catch (error) {
    resetForget("");
    showError(error.message);
  }
});

run(null, async () => {
  const health = await api("/api/health");
  llmOn = health.llm;
  $("health").textContent =
    `Text matching: ${health.embedder}. Language model: ${health.llm ? "on" : "off"}.`;
  await refresh();
});

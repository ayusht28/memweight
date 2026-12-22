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
  relevance: "Matches the question",
  recency: "How recent",
  importance: "Importance",
  frequency: "How often used",
};
const NEXT_CLEANUP = { keep: "will be kept", shorten: "will be trimmed", delete: "will be deleted" };
const THEMES = ["auto", "light", "dark"];
const EXAMPLE_GROUPS = ["add-text", "chat-text", "query-text"];

let llmOn = false;
let activeQuery = "";
let memories = [];
let filter = "all";
let loadNumber = 0;

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

const num = (value) => Number(value).toFixed(2);
const count = (value) => Number(value).toLocaleString();
const percent = (value) => `${Math.round(Number(value) * 100)}%`;
const plural = (n, word) => `${count(n)} ${word}${Number(n) === 1 ? "" : "s"}`;

function notice(id, text) {
  const box = $(id);
  box.textContent = text;
  box.hidden = !text;
}
const showError = (text) => notice("message", text);
const showSuccess = (text) => notice("success", text);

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
    throw new Error("Cannot reach the MemWeight server. Is it still running?");
  }
  let data = null;
  try {
    data = await response.json();
  } catch {
    // A failed request may have no JSON body; the status is reported below.
  }
  if (!response.ok || data === null) {
    let detail = data && data.detail;
    if (Array.isArray(detail)) detail = detail.map((d) => d.msg.replace("Value error, ", "")).join("; ");
    throw new Error(detail ? `That did not work: ${detail}` : `That did not work (error ${response.status}).`);
  }
  return data;
}

function busy(button, on) {
  if (!button) return;
  button.disabled = on;
  button.setAttribute("aria-busy", String(on));
}

// Run one user action: show it is loading, then success or the error.
async function run(button, action) {
  const hadFocus = Boolean(button) && document.activeElement === button;
  busy(button, true);
  showError("");
  showSuccess("");
  try {
    const done = await action();
    if (done) showSuccess(done);
  } catch (error) {
    showError(error.message);
  } finally {
    busy(button, false);
    // A disabled button loses focus; give it back to keyboard users.
    if (hadFocus && button.isConnected && !document.activeElement?.matches?.("input")) button.focus();
  }
}

function button(label, className, action) {
  const node = el("button", label, className);
  node.type = "button";
  node.addEventListener("click", () => run(node, action));
  return node;
}

function bar(share) {
  const outer = el("div", undefined, "bar");
  const inner = el("span");
  inner.style.width = percent(Math.max(0, Math.min(1, share)));
  outer.append(inner);
  return outer;
}

const budgetValue = (id) => ($(id).value === "" ? null : Number($(id).value));

function renderStats(stats) {
  const cards = [
    ["Memories in use", stats.active],
    ["Held back as suspicious", stats.quarantined],
    ["Replaced by newer facts", stats.replaced],
    ["Tokens saved so far", stats.tokens_saved],
  ];
  $("stats").replaceChildren(...cards.map(([label, value]) => {
    const card = el("div");
    card.append(el("dt", label), el("dd", count(value)));
    return card;
  }));
}

function flags(memory) {
  const box = el("div");
  const add = (text) => box.append(el("span", text, "flag"));
  if (memory.status === "quarantined") add("Held back: not sent to the chatbot");
  if (memory.status === "superseded") add("Replaced by a newer fact: not sent");
  if (memory.pii_kinds.length) add(`Personal data hidden: ${memory.pii_kinds.join(", ")}`);
  if (memory.poison_score > 0) {
    const why = memory.reasons.length ? `: ${memory.reasons.join(", ")}` : "";
    add(`Looks suspicious (risk ${num(memory.poison_score)}${why})`);
  }
  return box;
}

function details(memory) {
  const box = el("details");
  const list = el("ul");
  for (const [key, label] of Object.entries(FEATURE_NAMES)) {
    const known = key !== "relevance" || activeQuery;
    list.append(el("li", `${label}: ${known ? percent(memory.features[key]) : "ask a question first"}`));
  }
  list.append(el("li", `Size: ${plural(memory.tokens, "token")}, used ${plural(memory.access_count, "time")}`));
  list.append(el("li", `Next cleanup: ${NEXT_CLEANUP[memory.action] || memory.action}`));
  box.append(el("summary", `Why this score (${num(memory.score)})`), list);
  return box;
}

// A small form inside the card, so correcting works with the keyboard alone.
function correctForm(memory, buttons) {
  const form = el("form");
  const id = `correct-${memory.id}`;
  const label = el("label", "What is true now?");
  label.htmlFor = id;
  const input = el("input");
  input.id = id;
  input.type = "text";
  input.maxLength = 2000;
  input.required = true;
  input.value = memory.text;
  const save = el("button", "Save correction");
  save.type = "submit";
  const cancel = button("Cancel", "quiet", async () => { form.hidden = true; buttons.hidden = false; });
  form.append(label, input, save, cancel);
  form.hidden = true;
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    run(save, async () => {
      const saved = await api(`/api/memories/${memory.id}/correct`, "POST", { text: input.value });
      await refresh();
      if (saved.quarantined) throw new Error("The new text looks suspicious, so the old fact was kept.");
      return "Corrected. The old version is kept as history and is never sent.";
    });
  });
  return { form, input };
}

function memoryCard(memory) {
  const item = el("li", undefined, memory.status);
  const buttons = el("div", undefined, "buttons");
  const { form, input } = correctForm(memory, buttons);
  const path = `/api/memories/${encodeURIComponent(memory.id)}`;
  if (memory.status === "active") {
    buttons.append(button("Correct", "quiet", async () => {
      form.hidden = false;
      buttons.hidden = true;
      input.focus();
    }));
  } else {
    const label = memory.status === "quarantined" ? "Release" : "Restore";
    buttons.append(button(label, "quiet", async () => {
      if (memory.status === "quarantined" &&
          !window.confirm("Allow this text to be sent to the chatbot? Only do this if you trust it.")) return "";
      await api(`${path}/release`, "POST");
      await refresh();
      return "Done. It can be used again.";
    }));
  }
  buttons.append(button("Forget", "danger", async () => {
    if (!window.confirm("Forget this for good? Its older versions and chat text are erased too.")) return "";
    await api(path, "DELETE");
    $("compare").replaceChildren();
    await refresh();
    return "Forgotten. It has been erased from memory and chat history.";
  }));
  item.append(el("div", memory.text, "memory-text"), flags(memory), details(memory), buttons, form);
  return item;
}

function renderMemories() {
  const shown = memories.filter((m) => filter === "all" || m.status === filter);
  $("memory-rows").replaceChildren(...shown.map(memoryCard));
  $("empty").hidden = shown.length > 0;
}

async function loadMemories() {
  const number = ++loadNumber;
  const data = activeQuery
    ? await api("/api/memories/score", "POST", { query: activeQuery })
    : await api("/api/memories");
  if (number !== loadNumber) return; // a newer load has started
  memories = data.memories.slice().sort((a, b) => b.score - a.score);
  renderMemories();
  const weights = Object.entries(FEATURE_NAMES)
    .map(([key, label]) => `${label.toLowerCase()} ${percent(data.weights[key])}`);
  $("weights").textContent = `Score weights: ${weights.join(", ")}.`;
  $("relevance-note").textContent = activeQuery
    ? `Sorted by score for: ${activeQuery}`
    : "Sorted by score. Ask a question above to include how well each one matches.";
}

const loadStats = async () => renderStats(await api("/api/stats"));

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
    ? `Held back as suspicious (${saved.reasons.join(", ")}). It will not be sent.`
    : `Saved: ${saved.memory.text}`];
  if (saved.pii_kinds.length) notes.push(`Personal data was hidden (${saved.pii_kinds.join(", ")}).`);
  for (const old of saved.replaced) notes.push(`It replaces: ${old}`);
  return notes.join(" ");
}

// The message about a saved fact, with one-click buttons if it may update an older one.
function savedNote(saved) {
  const box = el("div");
  box.append(el("p", savedText(saved)));
  if (!saved.similar.length) return box;
  box.append(el("p", "Is this newer than one of these? Choose it so the old one is no longer sent.", "muted"));
  for (const old of saved.similar) {
    const row = el("div", undefined, "buttons");
    row.append(el("span", old.text), button("Replaces this", "quiet", async () => {
      await api(`/api/memories/${saved.memory.id}/replaces/${old.id}`, "POST");
      box.replaceChildren(el("p", `Saved: ${saved.memory.text} It replaces: ${old.text}`));
      $("compare").replaceChildren();
      await refresh();
      return "Updated. The old fact is kept as history and is never sent.";
    }));
    box.append(row);
  }
  return box;
}

function contextItems(result) {
  if (!result.items.length) return el("p", "Nothing from memory was selected.", "muted");
  const list = el("ul");
  for (const item of result.items) {
    const row = el("li", item.text);
    row.append(el("span", item.why, "why"));
    list.append(row);
  }
  return list;
}

function compareCard(name, result, most) {
  const card = el("article", undefined, name === "memweight" ? "main" : "");
  const items = el("details");
  items.append(el("summary", `Show ${plural(result.items.length, "item")} and why`), contextItems(result));
  items.open = name === "memweight";
  card.append(
    el("h3", STRATEGY_NAMES[name] || name),
    el("div", `${plural(result.tokens, "token")} sent`),
    bar(most ? result.tokens / most : 0),
    el("div", `${count(result.tokens_saved)} saved compared with full history`, "muted"),
    items,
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
    $("add-result").replaceChildren(savedNote(saved));
    $("add-form").reset();
    await refresh();
    return saved.quarantined ? "" : "Fact added.";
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
      ? data.saved.map(savedNote)
      : [el("p", "No new facts were saved from this message.", "muted")];
    const sent = `Memory sent with this message: ${plural(data.context.tokens, "token")}, ${count(data.context.tokens_saved)} saved.`;
    $("chat-result").replaceChildren(
      el("h3", "Reply"), reply, el("p", sent), contextItems(data.context), ...saved,
    );
    $("chat-text").value = "";
    await refresh();
    return "Message processed.";
  });
});

$("query-form").addEventListener("submit", (event) => {
  event.preventDefault();
  run(event.submitter, async () => {
    const query = $("query-text").value.trim();
    if (!query) throw new Error("Type a question first.");
    $("compare").replaceChildren(el("p", "Comparing...", "muted"));
    let data;
    try {
      data = await api("/api/compare", "POST", { query, budget: budgetValue("query-budget") });
    } catch (error) {
      $("compare").replaceChildren();
      throw error;
    }
    const results = Object.entries(data.results);
    const most = Math.max(...results.map(([, result]) => result.tokens));
    $("compare").replaceChildren(...results.map(([name, result]) => compareCard(name, result, most)));
    activeQuery = query;
    await loadMemories();
    return "";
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
      forgetList("Would be trimmed", report.shortened),
      forgetList("Would be deleted", report.deleted),
      el("p", `Would stay as they are: ${count(report.kept.length)}`),
    );
    $("forget-apply").disabled = report.shortened.length + report.deleted.length === 0;
  });
});

$("forget-apply").addEventListener("click", async (event) => {
  const node = event.currentTarget;
  if (!window.confirm("Apply the cleanup? Deleted memories cannot be restored.")) return;
  busy(node, true);
  showError("");
  try {
    const report = await api("/api/forget", "POST", { dry_run: false });
    await Promise.all([loadMemories(), loadStats()]);
    busy(node, false);
    resetForget(`Done. Trimmed ${count(report.shortened.length)}, deleted ${count(report.deleted.length)}.`);
    showSuccess("Cleanup finished.");
  } catch (error) {
    busy(node, false);
    resetForget("");
    showError(error.message);
  }
});

// Example buttons fill their box; the user still presses the action button.
for (const group of EXAMPLE_GROUPS) {
  for (const chip of document.querySelectorAll(`[data-target="${group}"] button`)) {
    chip.addEventListener("click", () => {
      $(group).value = chip.dataset.text;
      $(group).focus();
    });
  }
}

const filterButtons = [...document.querySelectorAll("[data-filter]")];
for (const chip of filterButtons) {
  chip.addEventListener("click", () => {
    filter = chip.dataset.filter;
    for (const other of filterButtons) other.setAttribute("aria-pressed", String(other === chip));
    renderMemories();
  });
}

function savedTheme() {
  try { return window.localStorage.getItem("theme") || "auto"; } catch { return "auto"; }
}
let theme = "auto";
function setTheme(next) {
  theme = next;
  if (theme === "auto") document.documentElement.removeAttribute("data-theme");
  else document.documentElement.setAttribute("data-theme", theme);
  $("theme").textContent = `Theme: ${theme}`;
  try { window.localStorage.setItem("theme", theme); } catch { /* private mode */ }
}
setTheme(THEMES.includes(savedTheme()) ? savedTheme() : "auto");
$("theme").addEventListener("click", () => {
  setTheme(THEMES[(THEMES.indexOf(theme) + 1) % THEMES.length]);
});

function measuredChart(chart) {
  const box = el("div", undefined, "chart");
  box.append(el("h3", chart.title), el("p", chart.note, "muted"));
  for (const row of chart.rows) {
    const line = el("div", undefined, "measure");
    const label = el("div", undefined, "label");
    label.append(el("span", row.label), el("strong", percent(row.value)));
    line.append(label, bar(row.value));
    box.append(line);
  }
  return box;
}

async function loadMeasured() {
  let data;
  try {
    data = await api("/static/results.json");
  } catch {
    return; // the saved results are optional
  }
  $("measured-note").textContent = data.note;
  $("measured-charts").replaceChildren(...data.charts.map(measuredChart));
}

run(null, async () => {
  const health = await api("/api/health");
  llmOn = health.llm;
  const matching = health.embedder.startsWith("hash") ? "simple word matching (test mode)" : "MiniLM";
  $("health").textContent =
    `Text matching: ${matching}. Language model: ${health.llm ? "on" : "off"}.`;
  await refresh();
  await loadMeasured();
});

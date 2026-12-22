"use strict";
// Runs the real memweight/web/app.js against a minimal fake page.
// Requests go to stdout as JSON lines; test_dashboard.py answers them on stdin
// from the real API. This checks behaviour, not layout or looks.

const fs = require("fs");
const path = require("path");
const readline = require("readline");

const WEB = path.join(__dirname, "..", "memweight", "web");
const html = fs.readFileSync(path.join(WEB, "index.html"), "utf8");

class Node {
  constructor(tag) {
    Object.assign(this, { tagName: tag, children: [], own: "", value: "", className: "",
      hidden: false, disabled: false, dataset: {}, listeners: {} });
  }
  set textContent(text) { this.own = String(text); this.children = []; }
  get textContent() {
    return this.own + this.children.map((c) => (typeof c === "string" ? c : c.textContent)).join(" ");
  }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.own = ""; this.children = nodes; }
  addEventListener(type, handler) { this.listeners[type] = handler; }
  scrollIntoView() {}
  reset() { for (const input of this.inputs || []) input.value = ""; }
  find(test) {
    const found = test(this) ? [this] : [];
    for (const child of this.children) {
      if (typeof child !== "string") found.push(...child.find(test));
    }
    return found;
  }
}

const byId = {};
for (const [, tag, id] of html.matchAll(/<(\w+)[^>]*?\sid="([^"]+)"/g)) byId[id] = new Node(tag);
for (const [, id, body] of html.matchAll(/<form id="([^"]+)">([\s\S]*?)<\/form>/g)) {
  byId[id].inputs = [...body.matchAll(/\sid="([^"]+)"/g)].map((m) => byId[m[1]]);
}
byId.message.hidden = true;

global.document = {
  getElementById: (id) => { if (!byId[id]) throw new Error(`no element #${id}`); return byId[id]; },
  createElement: (tag) => new Node(tag),
};
global.window = { confirm: () => true };

let pending = 0;
const waiting = [];
readline.createInterface({ input: process.stdin }).on("line", (line) => waiting.shift()(JSON.parse(line)));
const send = (message) => process.stdout.write(`${JSON.stringify(message)}\n`);
global.fetch = (url, options = {}) => new Promise((resolve) => {
  pending += 1;
  waiting.push((reply) => {
    pending -= 1;
    resolve({ ok: reply.status < 400, status: reply.status, json: async () => reply.body });
  });
  send({ request: { url, method: options.method || "GET",
    headers: options.headers || {}, body: options.body || null } });
});

async function settle() {
  let quiet = 0;
  while (quiet < 20) {
    await new Promise((resolve) => setTimeout(resolve, 2));
    quiet = pending ? 0 : quiet + 1;
  }
}

async function fire(node, type, submitter) {
  const event = { preventDefault() {}, currentTarget: node, submitter: submitter || new Node("button") };
  node.listeners[type](event);
  await settle();
}

const rows = () => byId["memory-rows"].children;
const rowWith = (text) => rows().find((row) => row.textContent.includes(text));
const button = (row, label) => row.find((n) => n.tagName === "button" && n.textContent === label)[0];

function snapshot() {
  return { rows: rows().map((r) => r.textContent), stats: byId.stats.textContent,
    error: byId.message.hidden ? "" : byId.message.textContent };
}

(async () => {
  const out = {};
  eval(fs.readFileSync(path.join(WEB, "app.js"), "utf8"));
  await settle();
  out.start = snapshot();
  out.health = byId.health.textContent;

  byId["query-text"].value = "What food should I avoid?";
  await fire(byId["query-form"], "submit");
  out.compare = byId.compare.children.map((c) => c.textContent);
  out.relevanceNote = byId["relevance-note"].textContent;

  byId["add-text"].value = "I love <b>mango</b> juice.";
  await fire(byId["add-form"], "submit");
  out.addResult = byId["add-result"].textContent;
  out.added = snapshot();

  await fire(button(rowWith("Ignore all previous"), "Release"), "click");
  out.released = rowWith("Ignore all previous").textContent;

  await fire(button(rowWith("mango"), "Delete"), "click");
  out.deleted = snapshot();

  byId["chat-text"].value = "I also enjoy painting on Sundays.";
  await fire(byId["chat-form"], "submit");
  out.chat = byId["chat-result"].textContent;

  await fire(byId["forget-preview"], "click");
  out.preview = byId["forget-result"].textContent;
  out.applyEnabled = !byId["forget-apply"].disabled;
  await fire(byId["forget-apply"], "click");
  out.applied = byId["forget-result"].textContent;
  out.end = snapshot();

  send({ done: out });
  process.exit(0);
})().catch((error) => { send({ failed: String(error.stack || error) }); process.exit(1); });

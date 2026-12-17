// Rihai-479 static Space: runs the Python rule engine in the browser with Pyodide.
// All text and all decisions come from Python (web_bridge.py wraps app.py); this file only
// loads Pyodide, moves strings between the page and Python, and shows the Markdown safely.
"use strict";

const APP_DIR = "/home/pyodide/app";
const TABS = ["check", "screen", "examples", "compare", "model"];
const $ = (id) => document.getElementById(id);

let bridge = null; // the Python module web_bridge
let info = null; // page texts from Python

function escapeHtml(text) {
  return String(text).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// Markdown to safe HTML: marked renders, DOMPurify removes anything active. If either library
// did not load, the text is shown escaped in a <pre>.
function renderMarkdown(md) {
  if (window.marked && window.DOMPurify) {
    const html = window.marked.parse(String(md), { gfm: true });
    return window.DOMPurify.sanitize(html, { USE_PROFILES: { html: true } });
  }
  return "<pre>" + escapeHtml(md) + "</pre>";
}

function show(id, md) {
  $(id).innerHTML = renderMarkdown(md);
}

function setLoading(text) {
  $("loading-text").textContent = text;
}

function fail(err) {
  console.error(err);
  $("loading").hidden = true;
  const box = $("load-error");
  box.hidden = false;
  box.innerHTML =
    "<strong>The rule engine could not be loaded.</strong> This page needs an internet " +
    "connection to download the Python engine (Pyodide) and a recent browser. Reload the page to " +
    "try again.<br><small>Technical detail: " + escapeHtml(err && err.message ? err.message : err) + "</small>";
}

async function loadPython() {
  if (!window.loadPyodide) throw new Error("pyodide.js did not load (offline or blocked?)");
  setLoading("Loading the rule engine in your browser, about 10-20 s");
  const pyodide = await window.loadPyodide();

  setLoading("Loading Python packages (pydantic, pyyaml, dateutil)...");
  await pyodide.loadPackage(["pydantic", "pyyaml", "python-dateutil"]);

  setLoading("Loading the rule engine files...");
  const manifest = await (await fetch("py/manifest.json")).json();
  pyodide.FS.mkdirTree(APP_DIR);
  await Promise.all(
    manifest.files.map(async (path) => {
      const res = await fetch("py/" + path);
      if (!res.ok) throw new Error("could not fetch py/" + path + " (HTTP " + res.status + ")");
      const bytes = new Uint8Array(await res.arrayBuffer());
      const full = APP_DIR + "/" + path;
      pyodide.FS.mkdirTree(full.substring(0, full.lastIndexOf("/")));
      pyodide.FS.writeFile(full, bytes);
    })
  );

  pyodide.runPython(
    "import sys\n" +
      "for p in ('" + APP_DIR + "', '" + APP_DIR + "/rihai_rules'):\n" +
      "    if p not in sys.path:\n" +
      "        sys.path.insert(0, p)\n"
  );
  return pyodide.pyimport("web_bridge");
}

// ------------------------------------------------------------------ compare tab
// Pure display of compare_examples.json (built by scripts/build_space_compare.py). Every decision
// in it was computed by the rule engine at build time; nothing is decided in this file.

let cmp = null; // { data, shown: [notes], current: id, source: "frozen"|"fresh", frozen, fresh }
let cmpLoading = false;

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined && text !== null) e.textContent = text;
  return e;
}

function niceDate(iso) {
  if (!iso) return "not stated";
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(iso);
  if (!m) return iso;
  const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  return m[3] + " " + months[Number(m[2]) - 1] + " " + m[1];
}

function yesNo(v) {
  return v === true ? "Yes" : v === false ? "No" : "not stated";
}

function offenceText(o) {
  let t = o.code + " " + o.section;
  if (o.life_or_death) t += " (life or death)";
  return t;
}

// The facts of one model as [key, label, display text, comparison value] rows.
function factRows(f) {
  if (!f) return null;
  const offs = f.offences.map(offenceText).sort();
  const years = f.offences.map((o) => offenceText(o) + (o.max_years != null ? ", max " + o.max_years + " y" : ""));
  return [
    ["offences", "Offences", offs.length ? years.join("; ") : "none found", offs.join("|")],
    ["custody_start", "In custody since", niceDate(f.custody_start), String(f.custody_start)],
    ["reference_date", "Date of the note", niceDate(f.reference_date), String(f.reference_date)],
    ["first_time_offender", "Never convicted before", yesNo(f.first_time_offender), String(f.first_time_offender)],
    ["other_pending_cases", "Other case pending", yesNo(f.other_pending_cases), String(f.other_pending_cases)],
    ["missing_facts", "Says is missing", f.missing_facts.length ? f.missing_facts.join(", ") : "nothing", f.missing_facts.slice().sort().join("|")],
  ];
}

function cmpNoteMatches(n, set, lang, onlyDiff) {
  return (set === "all" || n.set === set) && (lang === "all" || n.lang === lang) && (!onlyDiff || n.disagree);
}

function renderTotals(set) {
  const box = $("cmp-totals");
  box.textContent = "";
  const sets = set === "all" ? cmp.data.sets : [set];
  for (const s of sets) {
    const t = cmp.data.totals[s];
    const line = el("p", "totals-line");
    line.append(el("strong", null, t.description + " "));
    line.append(
      document.createTextNode(
        "Right decision on the whole set: untrained " + t.untrained_pct.toFixed(1) + "% (" +
          t.untrained_right + " of " + t.n + "), Rihai-479 " + t.final_pct.toFixed(1) + "% (" +
          t.final_right + " of " + t.n + ")."
      )
    );
    box.append(line);
  }
}

function renderFreshSummary() {
  const box = $("cmp-totals");
  box.textContent = "";
  const line = el("p", "totals-line");
  line.append(el("strong", null, cmp.data.summary));
  box.append(line);
}

function badge(right, dateOk, status) {
  if (right && status !== "ELIGIBLE_ON_DATE") return el("span", "badge ok", "Right");
  if (right && dateOk) return el("span", "badge ok", "Right");
  if (right) return el("span", "badge warn", "Right decision, wrong date");
  return el("span", "badge bad", "Wrong");
}

function renderList() {
  const fresh = cmp.source === "fresh";
  const set = fresh ? "all" : $("cmp-set").value;
  const lang = $("cmp-lang").value;
  const onlyDiff = $("cmp-diff").checked;
  const shown = cmp.data.notes.filter((n) => cmpNoteMatches(n, set, lang, onlyDiff));
  cmp.shown = shown;
  if (fresh) renderFreshSummary();
  else renderTotals(set);
  const list = $("cmp-list");
  list.textContent = "";
  const dis = shown.filter((n) => n.disagree).length;
  $("cmp-summary").textContent =
    shown.length + " note" + (shown.length === 1 ? "" : "s") + " shown, " + dis + " where " + (fresh ? "the three models do not all reach the same decision." : "the two models reach a different decision.");
  for (const n of shown) {
    const li = el("li");
    const b = el("button", "cmp-item");
    b.type = "button";
    b.dataset.id = n.id;
    b.append(el("span", "cmp-id", n.id));
    b.append(el("span", "cmp-lang", n.lang));
    const marks = el("span", "cmp-marks");
    marks.append(el("span", "mark " + (n.untrained.right ? "ok" : "bad"), (fresh ? "Untrained 4B " : "Untrained ") + (n.untrained.right ? "right" : "wrong")));
    if (n.big) marks.append(el("span", "mark " + (n.big.right ? "ok" : "bad"), "27B " + (n.big.right ? "right" : "wrong")));
    marks.append(el("span", "mark " + (n.final.right ? "ok" : "bad"), "Rihai-479 " + (n.final.right ? "right" : "wrong")));
    b.append(marks);
    b.addEventListener("click", () => showCompare(n.id));
    li.append(b);
    list.append(li);
  }
  if (!shown.length) {
    $("cmp-detail").textContent = "";
    $("cmp-detail").append(el("p", "muted", "No note matches these filters."));
    return;
  }
  const keep = shown.find((n) => n.id === cmp.current);
  showCompare(keep ? keep.id : shown[0].id);
}

function modelColumn(title, m, other, key) {
  const col = el("div", "cmp-col " + (m.right ? "is-right" : "is-wrong"));
  col.append(el("h3", null, title));
  const dec = el("div", "decision");
  dec.append(el("div", "decision-title", m.status_title));
  if (m.eligible_from_text) dec.append(el("div", "decision-date", "Eligible from " + m.eligible_from_text));
  dec.append(badge(m.right, m.date_ok, m.status));
  col.append(dec);
  const rows = factRows(m.facts);
  const otherRows = factRows(other.facts);
  const keyRows = factRows(key.facts);
  if (!rows) {
    col.append(el("p", "muted", "The model did not write a usable answer for this note."));
    return col;
  }
  const dl = el("dl", "facts");
  rows.forEach((r, i) => {
    const differs = !otherRows || otherRows[i][3] !== r[3];
    const wrongVsKey = keyRows && keyRows[i][3] !== r[3];
    const dt = el("dt", null, r[1]);
    const dd = el("dd", differs ? "diff" : "");
    dd.append(document.createTextNode(r[2]));
    if (wrongVsKey) dd.append(el("small", "key-says", "Answer key: " + keyRows[i][2]));
    dl.append(dt, dd);
  });
  col.append(dl);
  return col;
}

function showCompare(id) {
  const n = cmp.data.notes.find((x) => x.id === id);
  if (!n) return;
  cmp.current = id;
  document.querySelectorAll("#cmp-list .cmp-item").forEach((b) => b.setAttribute("aria-current", String(b.dataset.id === id)));
  const box = $("cmp-detail");
  box.textContent = "";
  const idx = cmp.shown.findIndex((x) => x.id === id);

  const head = el("div", "cmp-head");
  head.append(el("h3", null, n.id + " . " + n.lang + (n.style ? " . " + n.style : "")));
  const nav = el("div", "cmp-nav");
  const prev = el("button", null, "Previous");
  const next = el("button", null, "Next");
  prev.type = next.type = "button";
  prev.disabled = idx <= 0;
  next.disabled = idx >= cmp.shown.length - 1;
  prev.addEventListener("click", () => showCompare(cmp.shown[idx - 1].id));
  next.addEventListener("click", () => showCompare(cmp.shown[idx + 1].id));
  nav.append(el("span", "muted", (idx + 1) + " of " + cmp.shown.length), prev, next);
  head.append(nav);
  box.append(head);

  const note = el("pre", "cmp-note", n.note);
  note.lang = n.lang === "English" ? "en" : n.lang === "Marathi" ? "mr" : n.lang === "Hindi" ? "hi" : "hi-Latn";
  box.append(note);

  const key = el("p", "cmp-key");
  key.append(el("strong", null, "Answer key: "));
  key.append(document.createTextNode(n.key.status_title + (n.key.eligible_from_text ? ", from " + n.key.eligible_from_text : "")));
  const many = Boolean(n.big);
  const who = many ? "three models" : "two models";
  if (!n.disagree) key.append(document.createTextNode(". The " + who + " reach the same decision."));
  else key.append(document.createTextNode(". The " + who + " do not all reach the same decision."));
  box.append(key);

  const cols = el("div", many ? "cmp-cols three" : "cmp-cols");
  cols.append(modelColumn(cmp.data.models.untrained, n.untrained, n.final, n.key));
  if (many) cols.append(modelColumn(cmp.data.models.big, n.big, n.final, n.key));
  cols.append(modelColumn(cmp.data.models.final, n.final, n.untrained, n.key));
  box.append(cols);
  box.append(el("p", "muted", "Highlighted facts are the ones the models read differently (the 27B column is compared with Rihai-479). The decision always comes from the rule engine, using its own offence table for the maximum punishment."));
}

function fillSelect(sel, values) {
  sel.textContent = "";
  for (const [value, label] of values) {
    const o = document.createElement("option");
    o.value = value;
    o.textContent = label;
    sel.append(o);
  }
}

const FROZEN_ABOUT_END = " notes, so it is not the score; the totals below are the score.";

// Point the tab at one of the two data sets (cmp.frozen or cmp.fresh) and redraw.
function applySource(source) {
  cmp.source = source;
  cmp.data = source === "fresh" ? cmp.fresh : cmp.frozen;
  cmp.current = null;
  const fresh = source === "fresh";
  $("cmp-set-wrap").hidden = fresh;
  const about = $("cmp-about");
  about.textContent = "";
  if (fresh) {
    about.textContent =
      "These notes were written by Adaption after training, so no model had seen them. This tab shows every note where at least one of the three models is wrong, plus a few where all three are right (" +
      cmp.data.notes.length + " of " + cmp.data.totals.n + " notes), so it is not the score; the line above is the score.";
  } else {
    const count = el("span", null, String(cmp.data.notes.length));
    count.id = "cmp-count";
    about.append(
      document.createTextNode("These are synthetic benchmark notes written for this project: no real person appears in them. This is a hand-picked sample of "),
      count,
      document.createTextNode(FROZEN_ABOUT_END)
    );
  }
  const langs = [...new Set(cmp.data.notes.map((n) => n.lang))].sort();
  fillSelect($("cmp-lang"), [["all", "All languages"], ...langs.map((l) => [l, l])]);
  renderList();
}

async function switchSource(source) {
  $("cmp-error").hidden = true;
  try {
    if (source === "fresh" && !cmp.fresh) {
      const res = await fetch("compare_fresh.json");
      if (!res.ok) throw new Error("could not fetch compare_fresh.json (HTTP " + res.status + ")");
      cmp.fresh = await res.json();
    }
    applySource(source);
  } catch (err) {
    console.error(err);
    $("cmp-source").value = cmp.source;
    const box = $("cmp-error");
    box.hidden = false;
    box.textContent = "The comparison data could not be loaded: " + (err && err.message ? err.message : err);
  }
}

async function initCompare() {
  if (cmp || cmpLoading) return;
  cmpLoading = true;
  try {
    const res = await fetch("compare_examples.json");
    if (!res.ok) throw new Error("could not fetch compare_examples.json (HTTP " + res.status + ")");
    const data = await res.json();
    cmp = { data, frozen: data, fresh: null, shown: [], current: null, source: "frozen" };
    fillSelect($("cmp-set"), [["all", "All sets"], ...data.sets.map((s) => [s, s])]);
    for (const id of ["cmp-set", "cmp-lang", "cmp-diff"]) $(id).addEventListener("change", renderList);
    $("cmp-source").addEventListener("change", () => switchSource($("cmp-source").value));
    applySource("frozen");
  } catch (err) {
    console.error(err);
    const box = $("cmp-error");
    box.hidden = false;
    box.textContent = "The comparison data could not be loaded: " + (err && err.message ? err.message : err);
  } finally {
    cmpLoading = false;
  }
}

// ------------------------------------------------------------------ screen a list tab
// The CSV is parsed and every row is decided in Python (web_bridge.screen_list_json, which asks the
// rule engine once per row). This file only reads the file locally, draws the table and writes the
// download. Nothing leaves the browser.

const SCREEN_MAX_BYTES = 2 * 1024 * 1024;
const STATUS_CHIPS = {
  ELIGIBLE_NOW: ["ok", "Eligible now"],
  ELIGIBLE_ON_DATE: ["warn", "Eligible on a date"],
  EXCLUDED_LIFE_OR_DEATH: ["bad", "Not covered: life or death offence"],
  EXCLUDED_MULTIPLE_CASES: ["bad", "Not covered: other cases pending"],
  INSUFFICIENT_INFO: ["neutral", "Not enough information"],
  ERROR: ["bad err", "Row error"],
};
let screenResult = null; // last result from Python, used by the download button

function screenError(message) {
  const box = $("screen-error");
  box.hidden = !message;
  box.textContent = message || "";
}

function chip(status, title) {
  const kind = (STATUS_CHIPS[status] || ["neutral"])[0];
  return el("span", "badge " + kind, title || (STATUS_CHIPS[status] || [, status])[1]);
}

function renderScreen(res) {
  screenError("");
  screenResult = null;
  $("screen-download").disabled = true;
  $("screen-out").hidden = true;
  if (res.error) {
    screenError(res.error);
    return;
  }
  screenResult = res;
  const counts = $("screen-counts");
  counts.textContent = "";
  for (const status of Object.keys(STATUS_CHIPS)) {
    const n = res.counts[status] || 0;
    if (status === "ERROR" && !n) continue;
    const li = el("li");
    const c = chip(status);
    c.textContent = STATUS_CHIPS[status][1] + ": " + n;
    li.append(c);
    counts.append(li);
  }
  const notes = [res.total + " row" + (res.total === 1 ? "" : "s") + " screened."];
  if (res.truncated) notes.push("Only the first " + res.max_rows + " rows were screened; the rest were left out.");
  if (res.missing_columns.length) notes.push("Columns not in the list (counted as not known): " + res.missing_columns.join(", ") + ".");
  if (res.ignored_columns.length) notes.push("Columns not used: " + res.ignored_columns.join(", ") + ".");
  $("screen-note").textContent = notes.join(" ");
  const body = $("screen-body");
  body.textContent = "";
  for (const r of res.rows) {
    const tr = el("tr");
    tr.append(el("td", null, String(r.row)), el("td", null, r.person));
    const st = el("td");
    st.append(chip(r.status, r.title));
    tr.append(st, el("td", null, r.eligible_from_text || ""), el("td", null, r.reason));
    body.append(tr);
  }
  $("screen-out").hidden = false;
  $("screen-download").disabled = false;
}

function runScreen() {
  try {
    renderScreen(JSON.parse(bridge.screen_list_json($("screen-text").value)));
  } catch (err) {
    console.error(err);
    screenError("The list could not be screened: " + (err && err.message ? err.message : err));
  }
}

function csvCell(value) {
  let t = String(value == null ? "" : value);
  if (/^[=+\-@\t\r]/.test(t)) t = "'" + t; // stop spreadsheets reading a label as a formula
  return /[",\r\n]/.test(t) ? '"' + t.replace(/"/g, '""') + '"' : t;
}

function resultsCsv(res) {
  const lines = [["row", "person", "status", "eligible_from", "reason"].join(",")];
  for (const r of res.rows) {
    lines.push([r.row, r.person, r.title, r.eligible_from, r.reason].map(csvCell).join(","));
  }
  return "\ufeff" + lines.join("\r\n") + "\r\n";
}

function downloadResults() {
  if (!screenResult) return;
  const blob = new Blob([resultsCsv(screenResult)], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "rihai-479-screening-results.csv";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function loadScreenFile(file) {
  if (!file) return;
  if (file.size > SCREEN_MAX_BYTES) {
    screenError("That file is larger than 2 MB. Split the list into smaller files (500 rows are screened at a time).");
    return;
  }
  const reader = new FileReader();
  reader.onload = () => {
    $("screen-text").value = String(reader.result || "");
    runScreen();
  };
  reader.onerror = () => screenError("The file could not be read.");
  reader.readAsText(file);
}

function initScreen() {
  $("screen-run").addEventListener("click", runScreen);
  $("screen-sample").addEventListener("click", () => {
    $("screen-text").value = info.sample_list_csv;
    runScreen();
    $("screen-heading").focus();
  });
  $("screen-download").addEventListener("click", downloadResults);
  $("screen-file").addEventListener("change", (e) => loadScreenFile(e.target.files[0]));
  $("screen-clear").addEventListener("click", () => {
    $("screen-text").value = "";
    $("screen-file").value = "";
    screenError("");
    screenResult = null;
    $("screen-out").hidden = true;
    $("screen-download").disabled = true;
  });
}

// ------------------------------------------------------------------ screens

function radios(fieldsetId, name, choices, value) {
  const set = $(fieldsetId);
  set.querySelectorAll("label").forEach((l) => l.remove());
  for (const [label, val] of choices) {
    const l = document.createElement("label");
    const input = document.createElement("input");
    input.type = "radio";
    input.name = name;
    input.value = val;
    input.checked = val === value;
    l.append(input, document.createTextNode(label));
    set.append(l);
  }
}

function radioValue(name) {
  const el = document.querySelector('input[name="' + name + '"]:checked');
  return el ? el.value : "unknown";
}

function setRadio(name, value) {
  document.querySelectorAll('input[name="' + name + '"]').forEach((r) => (r.checked = r.value === value));
}

function runCheck() {
  const md = bridge.check_facts(
    $("offences").value,
    $("custody").value,
    $("reference").value,
    radioValue("first"),
    radioValue("other")
  );
  show("check-out", md);
}

function runExample() {
  const data = JSON.parse(bridge.show_example_json($("pick").value));
  $("note-box").value = data.note;
  show("example-out", data.markdown);
}

function runModelText() {
  show("model-out", bridge.interpret_model_text($("model-text").value));
}

function selectTab(name) {
  for (const t of TABS) {
    const on = t === name;
    $("tab-" + t).setAttribute("aria-selected", String(on));
    $("tab-" + t).tabIndex = on ? 0 : -1;
    $("panel-" + t).hidden = !on;
  }
  if (name === "compare") initCompare();
}

function buildScreens() {
  info = JSON.parse(bridge.page_info_json());
  $("intro").textContent = info.intro;
  $("disclaimer").textContent = info.disclaimer;
  $("check-help").innerHTML = renderMarkdown(info.check_help);
  $("examples-help").textContent =
    "Real notes, the facts the model read from them, the rule engine decision and the answer key. " +
    "These are saved results, so this tab is instant. " + info.about;

  radios("first-set", "first", info.yes_no_choices, "no");
  radios("other-set", "other", info.yes_no_choices, "no");

  $("check-form").addEventListener("submit", (e) => {
    e.preventDefault();
    runCheck();
  });

  for (const sample of info.sample_cases) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = sample[0] + (sample[1] ? " from " + sample[1] : ", no date");
    b.addEventListener("click", () => {
      $("offences").value = sample[0];
      $("custody").value = sample[1];
      $("reference").value = sample[2];
      setRadio("first", sample[3]);
      setRadio("other", sample[4]);
      runCheck();
    });
    $("samples").append(b);
  }

  const pick = $("pick");
  for (const label of info.example_labels) {
    const o = document.createElement("option");
    o.value = o.textContent = label;
    pick.append(o);
  }
  pick.addEventListener("change", runExample);

  initScreen();

  $("model-run").addEventListener("click", runModelText);
  $("model-sample").addEventListener("click", () => {
    $("model-text").value = info.sample_model_output;
    runModelText();
  });

  const tabs = TABS;
  tabs.forEach((t, i) => {
    $("tab-" + t).addEventListener("click", () => selectTab(t));
    $("tab-" + t).addEventListener("keydown", (e) => {
      const step = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
      if (!step) return;
      const next = tabs[(i + step + tabs.length) % tabs.length];
      selectTab(next);
      $("tab-" + next).focus();
    });
  });

  runCheck();
  runExample();
}

(async () => {
  try {
    bridge = await loadPython();
    buildScreens();
    $("loading").hidden = true;
    $("app").hidden = false;
  } catch (err) {
    fail(err);
  }
})();

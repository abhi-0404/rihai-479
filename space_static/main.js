// Rihai-479 static Space: runs the Python rule engine in the browser with Pyodide.
// All text and all decisions come from Python (web_bridge.py wraps app.py); this file only
// loads Pyodide, moves strings between the page and Python, and shows the Markdown safely.
"use strict";

const APP_DIR = "/home/pyodide/app";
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
  for (const t of ["check", "examples", "model"]) {
    const on = t === name;
    $("tab-" + t).setAttribute("aria-selected", String(on));
    $("tab-" + t).tabIndex = on ? 0 : -1;
    $("panel-" + t).hidden = !on;
  }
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

  $("model-run").addEventListener("click", runModelText);
  $("model-sample").addEventListener("click", () => {
    $("model-text").value = info.sample_model_output;
    runModelText();
  });

  const tabs = ["check", "examples", "model"];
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

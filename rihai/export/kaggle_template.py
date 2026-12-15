"""Kaggle kernel script template (a string, rendered by rihai.export.kaggle_runner).

The rendered text is a standalone script run on a Kaggle T4 GPU session with internet on. It:
  1. finds the private input dataset (code zip, bench files, adapter tarballs) under /kaggle/input;
  2. checks that the installed transformers knows Qwen3.5, and upgrades transformers, peft and
     accelerate only if it does not (or peft is missing);
  3. for each variant (the base model, or the base plus a LoRA adapter): loads the model in fp16 on
     one GPU, probes the logits for NaN or inf and reloads in fp32 if found, applies and merges the
     adapter (and checks the adapter really loaded), then runs every prompt arm over the bench split
     with greedy decoding, enable_thinking off, left padding and batch generation;
  4. writes /kaggle/working/out/<label>/<arm>/<split>/predictions.jsonl ({id, raw} rows) and
     /kaggle/working/out/run_meta.json (versions, dtype, timings).

Placeholders: __CONFIG_JSON__ is replaced by the job config (see KaggleRunner.render_kernel).
"""

KERNEL_TEMPLATE = r'''
import gc
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path

CONFIG = json.loads(r"""__CONFIG_JSON__""")
OUT = Path("/kaggle/working/out")
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()
META = {"config": CONFIG, "runs": [], "started": time.strftime("%Y-%m-%d %H:%M:%S")}


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def save_meta():
    META["elapsed_s"] = round(time.time() - T0, 1)
    (OUT / "run_meta.json").write_text(json.dumps(META, indent=2), encoding="utf-8")


def sh(cmd):
    log("$", cmd)
    return subprocess.run(cmd, shell=True, check=False)


# ------------------------------------------------------------------ 1. inputs
# Kaggle unpacks .zip and .tar.gz files in a dataset into folders named after the file, so each
# input is looked up as an unpacked folder first and as the archive second.
def list_inputs():
    lines = []
    for root, dirs, files in os.walk("/kaggle/input"):
        lines.append(f"{root}: dirs={dirs[:8]} files={files[:8]}")
        if len(lines) > 40:
            break
    return "\n".join(lines)


def find_input(name):
    for root, _dirs, files in os.walk("/kaggle/input"):
        if name in files:
            return Path(root) / name
    raise FileNotFoundError(f"{name} not found under /kaggle/input:\n{list_inputs()}")


def find_code_root():
    for root, dirs, _files in os.walk("/kaggle/input"):
        if "rihai" in dirs and (Path(root) / "rihai/eval/prompts/__init__.py").exists():
            return Path(root)
    zpath = find_input("rihai_code.zip")
    dest = Path("/kaggle/tmp/repo")
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(dest)
    return dest


def find_adapter_dir(variant):
    want = f"adapter_{variant}"
    for root, dirs, _files in os.walk("/kaggle/input"):
        if want in dirs:
            hits = list((Path(root) / want).rglob("adapter_config.json"))
            if hits:
                return hits[0].parent
    tarball = find_input(f"{want}.tar.gz")
    adir = Path(f"/kaggle/tmp/{want}")
    adir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tarball) as tf:
        tf.extractall(adir)
    return list(adir.rglob("adapter_config.json"))[0].parent


REPO = find_code_root()
sys.path.insert(0, str(REPO))
bench_path = find_input(f"bench_{CONFIG['split']}.jsonl")
log("code", REPO, "bench", bench_path)

# ------------------------------------------------------------------ 2. libraries
probe = (
    "import transformers, sys\n"
    "from transformers.models.auto.configuration_auto import CONFIG_MAPPING\n"
    "print(transformers.__version__, 'qwen3_5' in CONFIG_MAPPING)\n"
)
res = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
log("transformers probe:", res.stdout.strip(), res.stderr.strip()[-300:])
has_qwen35 = res.returncode == 0 and res.stdout.strip().endswith("True")
need_peft = any(v != "base" for v in CONFIG["variants"])
if need_peft:
    pres = subprocess.run([sys.executable, "-c", "import peft; print(peft.__version__)"],
                          capture_output=True, text=True)
    log("peft probe:", pres.stdout.strip(), pres.stderr.strip()[-200:])
    peft_ok = pres.returncode == 0
else:
    peft_ok = True
pkgs = []
if not has_qwen35:
    pkgs += ["transformers", "accelerate"]
if not peft_ok:
    pkgs += ["peft", "accelerate"]
if pkgs:
    sh(f"{sys.executable} -m pip install -q -U {' '.join(sorted(set(pkgs)))}")
META["pip_installed"] = sorted(set(pkgs))
if need_peft:
    # Kaggle ships torchao 0.10; current peft refuses to load LoRA when torchao < 0.16 is
    # present. We never use torchao, so remove it from this VM only.
    sh(f"{sys.executable} -m pip uninstall -y -q torchao")
    META["pip_uninstalled"] = ["torchao"]

# Long prompts (rule_in_prompt, 4B) fragment the T4's 15 GB; must be set before torch loads.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from rihai.eval.predict import load_decoding, run_predictions  # noqa: E402
from rihai.eval.prompts import build_arm_prompt  # noqa: E402
from rihai.eval.score import note_of, read_jsonl, write_jsonl  # noqa: E402

META["transformers"] = transformers.__version__
META["torch"] = torch.__version__
META["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
META["n_gpu"] = torch.cuda.device_count()
log("transformers", transformers.__version__, "torch", torch.__version__, "gpu", META["gpu"])
assert torch.cuda.is_available(), "no GPU in this session"

DECODING = load_decoding()
log("decoding", DECODING)
BENCH = read_jsonl(bench_path)
if CONFIG.get("limit"):
    BENCH = BENCH[: int(CONFIG["limit"])]
log("bench rows", len(BENCH))

MODEL_ID = CONFIG["model"]
TOK = AutoTokenizer.from_pretrained(MODEL_ID, padding_side="left")
TOK.padding_side = "left"
if TOK.pad_token is None:
    TOK.pad_token = TOK.eos_token


def chat(prompt):
    return TOK.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=bool(DECODING["enable_thinking"]),
    )


# ------------------------------------------------------------------ 3. model loading
def lora_b_abs_sum(model):
    """(modules, total |B|, modules whose B is still all zero, i.e. did not receive weights)."""
    total = 0.0
    n = 0
    zero = 0
    for name, p in model.named_parameters():
        if "lora_B" in name:
            n += 1
            s = float(p.detach().float().abs().sum().item())
            total += s
            zero += s == 0.0
    return n, total, zero


def model_size_b(model_id):
    """Parameter count in billions read from the id (e.g. 'Qwen/Qwen3.5-9B' -> 9.0), else 0."""
    import re

    m = re.search(r"(\d+(?:\.\d+)?)B\b", model_id)
    return float(m.group(1)) if m else 0.0


def load_base(dtype):
    # A 7B+ model in fp16 does not fit one 16 GB T4: split it over both T4s. Smaller models stay
    # on GPU 0 so earlier results are reproduced exactly.
    if model_size_b(MODEL_ID) >= 7 and torch.cuda.device_count() > 1:
        kwargs = dict(device_map="auto")
    else:
        kwargs = dict(device_map={"": 0})
    META["device_map"] = str(kwargs["device_map"])
    try:
        m = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype, **kwargs)
    except TypeError:
        m = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype, **kwargs)
    m.eval()
    return m


def remap_adapter_keys(adapter_dir, model):
    """AutoScientist trains Qwen3.5 as the multimodal wrapper, so adapter keys read
    `...model.language_model.layers.N`. The text-only CausalLM names them `...model.layers.N`;
    without this rename peft attaches nothing. Returns a dir whose keys match `model`."""
    from safetensors.torch import load_file, save_file

    names = {n for n, _ in model.named_modules()}
    if any(".language_model." in n or n.startswith("language_model") for n in names):
        return adapter_dir
    weights = load_file(str(Path(adapter_dir) / "adapter_model.safetensors"))
    if not any(".language_model." in k for k in weights):
        return adapter_dir
    out = Path("/kaggle/tmp") / (Path(adapter_dir).name + "_remapped")
    out.mkdir(parents=True, exist_ok=True)
    for f in Path(adapter_dir).iterdir():
        if f.is_file() and f.name != "adapter_model.safetensors":
            shutil.copyfile(f, out / f.name)
    renamed = {k.replace(".language_model.", "."): v for k, v in weights.items()}
    save_file(renamed, str(out / "adapter_model.safetensors"))
    log("adapter keys remapped: language_model prefix removed,", len(renamed), "tensors")
    META["adapter_remapped"] = True
    return out


def load_variant(variant, dtype):
    """Base model, plus merged LoRA adapter when variant != 'base'. Verifies the adapter loaded."""
    model = load_base(dtype)
    log("loaded", type(model).__name__, "dtype", next(model.parameters()).dtype)
    if variant == "base":
        return model
    from peft import PeftModel

    cfg = remap_adapter_keys(find_adapter_dir(variant), model)
    peft_model = PeftModel.from_pretrained(model, str(cfg), is_trainable=False)
    n_b, b_sum, n_zero = lora_b_abs_sum(peft_model)
    log("adapter modules (lora_B)", n_b, "sum|B|", b_sum, "all-zero modules", n_zero)
    if n_b == 0 or b_sum == 0.0 or n_zero:
        raise RuntimeError(
            f"adapter did not load fully: {n_b} lora_B modules, {n_zero} of them all zero"
        )
    merged = peft_model.merge_and_unload()
    merged.eval()
    return merged


def nan_probe(model, prompts):
    texts = [chat(p) for p in prompts]
    enc = TOK(texts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **enc, max_new_tokens=8, do_sample=False, output_scores=True,
            return_dict_in_generate=True, pad_token_id=TOK.pad_token_id,
        )
    finite = all(bool(torch.isfinite(s).all().item()) for s in out.scores)
    n_in = enc["input_ids"].shape[1]
    sample = TOK.batch_decode(out.sequences[:, n_in:], skip_special_tokens=True)
    return finite, sample


class HFBackend:
    def __init__(self, model):
        self.model = model

    def generate(self, prompts):
        texts = [chat(p) for p in prompts]
        enc = TOK(texts, return_tensors="pt", padding=True).to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(
                **enc,
                max_new_tokens=int(DECODING["max_tokens"]),
                do_sample=False,
                pad_token_id=TOK.pad_token_id,
            )
        new = out[:, enc["input_ids"].shape[1]:]
        return TOK.batch_decode(new, skip_special_tokens=True)


def free_gpu():
    """Release GPU memory. The caller must drop its own model reference first (`model = None`):
    deleting a parameter inside a helper does not free the caller's object."""
    gc.collect()
    torch.cuda.empty_cache()


# ------------------------------------------------------------------ 4. run
def run_arm(model, label, arm, dtype_name):
    out_dir = OUT / label / arm / CONFIG["split"]
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / "predictions.jsonl"
    prompts = {r["id"]: build_arm_prompt(arm, note_of(r)) for r in BENCH}
    lens = {i: len(TOK(p)["input_ids"]) for i, p in prompts.items()}
    order = sorted(BENCH, key=lambda r: -lens[r["id"]])  # longest first: OOM shows early
    bs = int(CONFIG["batch_size"].get(arm, 4))
    log(label, arm, "n", len(order), "max prompt tokens", max(lens.values()), "batch", bs)
    tmp = out_dir / "partial_sorted.jsonl"
    t = time.time()
    while True:
        try:
            # resume=True (default) keeps rows already written, so a retry only redoes the rest
            run_predictions(
                order, HFBackend(model), out_path=tmp, batch_size=bs,
                prompt_fn=lambda row: prompts[row["id"]],
            )
            break
        except torch.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            if bs == 1:
                raise
            bs //= 2
            META.setdefault("oom_backoff", []).append({"label": label, "arm": arm, "batch": bs})
            save_meta()
            log(label, arm, "CUDA OOM, retrying with batch", bs)
    by_id = {r["id"]: r["raw"] for r in read_jsonl(tmp)}
    rows = [{"id": r["id"], "raw": by_id[r["id"]]} for r in BENCH]
    write_jsonl(final, rows)
    tmp.unlink()
    secs = round(time.time() - t, 1)
    n_json = sum(1 for r in rows if "{" in r["raw"])
    n_bang = sum(1 for r in rows if r["raw"].strip() and set(r["raw"].strip()) <= set("!"))
    META["runs"].append({
        "label": label, "arm": arm, "split": CONFIG["split"], "n": len(rows), "seconds": secs,
        "dtype": dtype_name, "has_brace": n_json, "only_bang": n_bang,
        "empty": sum(1 for r in rows if not r["raw"].strip()),
        "max_prompt_tokens": max(lens.values()),
    })
    save_meta()
    log(label, arm, "done in", secs, "s; with '{':", n_json, "/", len(rows))


def main():
    for variant in CONFIG["variants"]:
        label = CONFIG["labels"][variant]
        dtype_name = CONFIG["dtype"]
        dtype = getattr(torch, dtype_name)
        model = load_variant(variant, dtype)
        if dtype_name == "float16":
            probe_prompts = [
                build_arm_prompt(CONFIG["arms"][0], note_of(r)) for r in BENCH[:2]
            ]
            finite, sample = nan_probe(model, probe_prompts)
            log("fp16 probe finite:", finite, "sample:", sample)
            if not finite:
                META.setdefault("fp16_nan", []).append(variant)
                log("NaN/inf logits in fp16, reloading in float32")
                model = None
                free_gpu()
                dtype_name = "float32"
                model = load_variant(variant, torch.float32)
        for arm in CONFIG["arms"]:
            run_arm(model, label, arm, dtype_name)
        model = None
        free_gpu()
        log("freed", variant, "cuda allocated GiB", round(torch.cuda.memory_allocated() / 2**30, 2))
    log("all done")
    save_meta()


try:
    main()
except BaseException as exc:  # keep partial outputs and the reason
    import traceback

    META["error"] = "".join(traceback.format_exception(exc))[-4000:]
    save_meta()
    raise
'''

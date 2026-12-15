"""Kaggle kernel script template for the merge + GGUF dry run (rendered by KaggleRunner.export).

The rendered text is a standalone script run on a PRIVATE Kaggle CPU session (no GPU, internet on).
It never needs the laptop to hold torch, transformers or llama.cpp. Steps:
  1. find the private input dataset <user>/rihai-eval-inputs (code, bench file, adapter): unpacked
     folders first, archives second (Kaggle unpacks .zip and .tar.gz uploads);
  2. check that transformers knows Qwen3.5, make sure peft is present, uninstall torchao (Kaggle
     ships 0.10 which breaks current peft; it is not used here);
  3. load the base model on CPU (float16, float32 as fallback), apply the LoRA with peft,
     merge_and_unload, save merged weights and tokenizer to /kaggle/tmp (not to the outputs);
  4. get llama.cpp at a pinned release tag: source tarball (convert_hf_to_gguf.py) plus the prebuilt
     Linux x64 release binaries (cmake build as fallback);
  5. convert to GGUF f16, quantize to Q4_K_M (and Q8_0), record sizes and sha256;
  6. run llama-completion on the first N dev items with the project prompt and the model chat
     template (enable_thinking off), save raw outputs, tokens per second, JSON validity;
  7. optional parity check: greedy HF generation of the first tokens of the same items from the
     merged model, compared with the GGUF output text.
Outputs: /kaggle/working/export/ (small: run_meta.json, sample_outputs.jsonl, step logs) and
/kaggle/working/gguf/ (GGUF files; Q4_K_M always, the others only while the total stays under the
size budget). The fetch command skips /gguf unless asked.

Placeholder: __CONFIG_JSON__ is replaced by the job config (see KaggleRunner.render_export).
"""

KERNEL_TEMPLATE = r'''
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path

CONFIG = json.loads(r"""__CONFIG_JSON__""")
OUT = Path("/kaggle/working/export")
GGUF_OUT = Path("/kaggle/working/gguf")
TMP = Path("/kaggle/tmp")
for _d in (OUT, GGUF_OUT, TMP):
    _d.mkdir(parents=True, exist_ok=True)
T0 = time.time()
META = {
    "config": CONFIG,
    "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    "steps": {},
    "files": {},
    "errors": [],
}


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def save_meta():
    META["elapsed_s"] = round(time.time() - T0, 1)
    (OUT / "run_meta.json").write_text(json.dumps(META, indent=2), encoding="utf-8")


class Step:
    """Time a step and record it in META; errors are recorded, then re-raised."""

    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.t = time.time()
        log("== step:", self.name)
        return self

    def __exit__(self, etype, exc, tb):
        META["steps"][self.name] = {
            "seconds": round(time.time() - self.t, 1),
            "ok": etype is None,
        }
        save_meta()
        return False


def run(cmd, check=True, timeout=None, env=None, log_name=None, cwd=None):
    """Run a command, keep the full output in a log file and echo the tail. Returns (rc, out)."""
    log("$", cmd if isinstance(cmd, str) else " ".join(map(str, cmd)))
    t = time.time()
    res = subprocess.run(
        cmd, shell=isinstance(cmd, str), capture_output=True, text=True, timeout=timeout,
        env={**os.environ, **(env or {})}, cwd=cwd, stdin=subprocess.DEVNULL,
    )
    text = (res.stdout or "") + (res.stderr or "")
    if log_name:
        (OUT / f"{log_name}.log").write_text(text, encoding="utf-8")
    log(f"rc={res.returncode} in {time.time() - t:.1f}s; tail:\n" + text[-1500:])
    if check and res.returncode != 0:
        raise RuntimeError(f"command failed (rc={res.returncode}): {cmd}\n{text[-2500:]}")
    return res.returncode, res.stdout or "", res.stderr or ""


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def record_file(key, path):
    path = Path(path)
    META["files"][key] = {
        "name": path.name, "bytes": path.stat().st_size, "sha256": sha256_of(path),
    }
    log("file", key, META["files"][key])
    save_meta()


# ------------------------------------------------------------------ 1. inputs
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
    dest = TMP / "repo"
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
    adir = TMP / want
    adir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tarball) as tf:
        tf.extractall(adir)
    return list(adir.rglob("adapter_config.json"))[0].parent


def main():
    nproc = os.cpu_count() or 2
    META["cpu_count"] = nproc
    META["mem_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    META["disk_free_gb"] = {
        p: round(shutil.disk_usage(p).free / 2**30, 1) for p in ("/kaggle/working", "/kaggle/tmp")
    }
    log("cpus", nproc, "mem GB", META["mem_gb"], "disk", META["disk_free_gb"])

    with Step("inputs"):
        repo = find_code_root()
        sys.path.insert(0, str(repo))
        bench_path = find_input(f"bench_{CONFIG['split']}.jsonl")
        adapter_dir = find_adapter_dir(CONFIG["adapter"])
        log("code", repo, "bench", bench_path, "adapter", adapter_dir)
        META["adapter_files"] = {
            p.name: p.stat().st_size for p in sorted(adapter_dir.iterdir()) if p.is_file()
        }

    # ---------------------------------------------------------------- 2. libraries
    with Step("libraries"):
        probe = (
            "import transformers\n"
            "from transformers.models.auto.configuration_auto import CONFIG_MAPPING\n"
            "print(transformers.__version__, 'qwen3_5' in CONFIG_MAPPING)\n"
        )
        res = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
        log("transformers probe:", res.stdout.strip(), res.stderr.strip()[-300:])
        pkgs = []
        if not (res.returncode == 0 and res.stdout.strip().endswith("True")):
            pkgs += ["transformers", "accelerate"]
        pres = subprocess.run(
            [sys.executable, "-c", "import peft; print(peft.__version__)"],
            capture_output=True, text=True,
        )
        log("peft probe:", pres.stdout.strip(), pres.stderr.strip()[-200:])
        if pres.returncode != 0:
            pkgs += ["peft", "accelerate"]
        pkgs += ["sentencepiece", "gguf"]  # convert_hf_to_gguf.py needs both
        META["pip_installed"] = sorted(set(pkgs))
        run(f"{sys.executable} -m pip install -q -U {' '.join(sorted(set(pkgs)))}", check=False,
            log_name="pip_install")
        # Kaggle ships torchao 0.10; current peft refuses LoRA when torchao < 0.16 is present.
        run(f"{sys.executable} -m pip uninstall -y -q torchao", check=False)
        META["pip_uninstalled"] = ["torchao"]

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    META["torch"] = torch.__version__
    META["transformers"] = transformers.__version__
    META["gpu"] = torch.cuda.is_available()
    try:
        import peft

        META["peft"] = peft.__version__
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"peft is not importable: {exc}")
    log("torch", torch.__version__, "transformers", transformers.__version__, "peft", META["peft"])

    from rihai.eval.parse import parse_model_output
    from rihai.eval.predict import load_decoding
    from rihai.eval.prompts import build_arm_prompt
    from rihai.eval.score import gold_from_row, note_of, read_jsonl

    decoding = load_decoding()
    META["decoding"] = decoding
    bench = read_jsonl(bench_path)[: int(CONFIG["n_items"])]
    model_id = CONFIG["model"]
    tok = AutoTokenizer.from_pretrained(model_id)

    def chat(prompt):
        return tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=bool(decoding["enable_thinking"]),
        )

    items = []
    for row in bench:
        prompt = build_arm_prompt(CONFIG["arm"], note_of(row))
        items.append({"id": row["id"], "row": row, "text": chat(prompt)})
    log("items", [i["id"] for i in items], "prompt chars", [len(i["text"]) for i in items])

    # ---------------------------------------------------------------- 3. merge
    merged_dir = TMP / "merged"
    hf_outputs = {}
    with Step("merge"):
        from peft import PeftModel

        # The LoRA keys name the module tree they were trained on. AutoModelForCausalLM loads the
        # text-only Qwen3_5ForCausalLM (keys model.layers.N...), but this adapter was trained on
        # Qwen3_5ForConditionalGeneration (keys model.language_model.layers.N...). With the wrong
        # class peft loads nothing (all lora_B stay zero), so the class is chosen from the keys.
        with open(adapter_dir / "adapter_model.safetensors", "rb") as handle:
            header_n = struct.unpack("<Q", handle.read(8))[0]
            adapter_keys = [k for k in json.loads(handle.read(header_n)) if k != "__metadata__"]
        META["adapter_key_example"] = adapter_keys[0] if adapter_keys else None
        use_vlm = any(".language_model." in k for k in adapter_keys)
        if use_vlm:
            from transformers import AutoModelForImageTextToText as ModelClass
        else:
            ModelClass = AutoModelForCausalLM
        META["model_class_used"] = ModelClass.__name__
        log("adapter key example:", META["adapter_key_example"], "->", ModelClass.__name__)

        def load(dtype):
            try:
                return ModelClass.from_pretrained(model_id, dtype=dtype, low_cpu_mem_usage=True)
            except TypeError:
                return ModelClass.from_pretrained(
                    model_id, torch_dtype=dtype, low_cpu_mem_usage=True
                )

        dtype_name = CONFIG["dtype"]
        merged = None
        for attempt in (dtype_name, "float32"):
            try:
                model = load(getattr(torch, attempt))
                model.eval()
                log("loaded", type(model).__name__, "dtype", next(model.parameters()).dtype)
                peft_model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)
                n_b = 0
                n_zero = 0
                b_sum = 0.0
                for name, p in peft_model.named_parameters():
                    if "lora_B" in name:
                        n_b += 1
                        s = float(p.detach().float().abs().sum().item())
                        b_sum += s
                        n_zero += s == 0.0
                log("adapter modules (lora_B)", n_b, "sum|B|", b_sum, "all-zero", n_zero)
                if n_b == 0 or b_sum == 0.0 or n_zero:
                    raise RuntimeError("adapter did not load: lora_B missing or all zero")
                META["adapter_lora_B_modules"] = n_b
                META["adapter_lora_B_abs_sum"] = b_sum
                merged = peft_model.merge_and_unload()
                merged.eval()
                META["merge_dtype"] = attempt
                break
            except Exception as exc:  # noqa: BLE001
                if "adapter did not load" in str(exc) or attempt == "float32":
                    raise
                META["errors"].append(f"merge in {attempt} failed, retrying float32: {exc}"[:600])
                log("merge failed in", attempt, "retrying in float32:", exc)
        merged = merged.to(torch.float16)
        META["merged_class"] = type(merged).__name__
        META["merged_params"] = sum(p.numel() for p in merged.parameters())
        if merged_dir.exists():
            shutil.rmtree(merged_dir)
        merged.save_pretrained(str(merged_dir), safe_serialization=True, max_shard_size="5GB")
        tok.save_pretrained(str(merged_dir))
        saved = {p.name: p.stat().st_size for p in sorted(merged_dir.iterdir()) if p.is_file()}
        META["merged_files"] = saved
        META["merged_total_bytes"] = sum(saved.values())
        META["merged_sha256"] = {
            n: sha256_of(merged_dir / n) for n in saved if n.endswith(".safetensors")
        }
        cfg = json.loads((merged_dir / "config.json").read_text(encoding="utf-8"))
        META["merged_architectures"] = cfg.get("architectures")
        META["merged_model_type"] = cfg.get("model_type")
        log("merged saved", META["merged_total_bytes"], "bytes", cfg.get("architectures"))

        if CONFIG.get("hf_check_tokens"):
            try:
                t = time.time()
                merged = merged.to(torch.float32)
                for it in items:
                    enc = tok(it["text"], return_tensors="pt")
                    with torch.no_grad():
                        out = merged.generate(
                            **enc, max_new_tokens=int(CONFIG["hf_check_tokens"]),
                            do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id,
                        )
                    hf_outputs[it["id"]] = tok.decode(
                        out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True
                    )
                META["hf_check_seconds"] = round(time.time() - t, 1)
                log("hf check outputs", hf_outputs)
            except Exception as exc:  # noqa: BLE001 - the parity check is optional
                META["errors"].append(f"hf parity check failed: {exc}"[:600])
                log("hf parity check failed:", exc)
        del merged, model, peft_model

    # ---------------------------------------------------------------- 4. llama.cpp
    tag = CONFIG["llama_tag"]
    src_dir = None
    bin_dir = None
    with Step("llama_cpp_fetch"):
        src_tgz = TMP / "llama_src.tar.gz"
        run(["curl", "-sSL", "--fail", "-o", str(src_tgz),
             f"https://github.com/ggml-org/llama.cpp/archive/refs/tags/{tag}.tar.gz"])
        with tarfile.open(src_tgz) as tf:
            tf.extractall(TMP)
        src_dir = next(p for p in TMP.iterdir() if p.is_dir() and p.name.startswith("llama.cpp-"))
        META["llama_src"] = src_dir.name
        convert = src_dir / "convert_hf_to_gguf.py"
        conv_files = [convert, *sorted((src_dir / "conversion").glob("*.py"))]
        has_arch = any(
            "Qwen3_5" in f.read_text(encoding="utf-8", errors="ignore")
            for f in conv_files if f.exists()
        )
        META["llama_supports_qwen3_5_convert"] = bool(has_arch)
        log("converter knows Qwen3_5:", has_arch)

        bin_tgz = TMP / "llama_bin.tar.gz"
        rc, _o, _e = run(["curl", "-sSL", "--fail", "-o", str(bin_tgz),
                          f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}/"
                          f"llama-{tag}-bin-ubuntu-x64.tar.gz"], check=False)
        binary_ok = False
        if rc == 0:
            bdir = TMP / "llama_bin"
            bdir.mkdir(exist_ok=True)
            with tarfile.open(bin_tgz) as tf:
                tf.extractall(bdir)
            quant = next(iter(bdir.rglob("llama-quantize")), None)
            comp = next(iter(bdir.rglob("llama-completion")), None)
            if quant is not None and comp is not None:
                bin_dir = quant.parent
                env = {"LD_LIBRARY_PATH": f"{bin_dir}:" + os.environ.get("LD_LIBRARY_PATH", "")}
                rc2, o2, e2 = run([str(quant), "--help"], check=False, env=env)
                broken = rc2 == 127 or "GLIBC" in (o2 + e2) or "cannot open shared" in (o2 + e2)
                binary_ok = not broken and (comp.exists())
        META["llama_binary"] = "release" if binary_ok else None
        if not binary_ok:
            log("release binaries unusable, building with cmake")
            build = TMP / "llama_build"
            run(["cmake", "-S", str(src_dir), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release",
                 "-DLLAMA_CURL=OFF", "-DGGML_NATIVE=ON"], log_name="cmake_config")
            run(["cmake", "--build", str(build), "--target", "llama-quantize", "llama-completion",
                 "-j", str(nproc)], log_name="cmake_build", timeout=3 * 3600)
            bin_dir = build / "bin"
            META["llama_binary"] = "cmake"
        llama_env = {"LD_LIBRARY_PATH": f"{bin_dir}:" + os.environ.get("LD_LIBRARY_PATH", "")}

    # ---------------------------------------------------------------- 5. convert + quantize
    f16 = TMP / "model-f16.gguf"
    with Step("convert_f16"):
        run([sys.executable, str(src_dir / "convert_hf_to_gguf.py"), str(merged_dir),
             "--outfile", str(f16), "--outtype", "f16"], log_name="convert", cwd=str(src_dir))
        record_file("f16", f16)

    quants = {}
    for qtype in CONFIG["quants"]:
        out_path = TMP / f"model-{qtype}.gguf"
        with Step(f"quantize_{qtype}"):
            run([str(bin_dir / "llama-quantize"), str(f16), str(out_path), qtype],
                env=llama_env, log_name=f"quantize_{qtype}")
            record_file(qtype, out_path)
            quants[qtype] = out_path

    # keep GGUF files in /kaggle/working only while the total stays under the budget
    budget = int(float(CONFIG["size_budget_gb"]) * 2**30)
    kept = []
    total = 0
    order = ["Q4_K_M", *[q for q in CONFIG["quants"] if q != "Q4_K_M"], "f16"]
    for key in order:
        src = quants.get(key) or (f16 if key == "f16" else None)
        if src is None or not src.exists():
            continue
        size = src.stat().st_size
        if key == "Q4_K_M" or total + size <= budget:
            shutil.copyfile(src, GGUF_OUT / f"rihai-479-{key.lower()}.gguf")
            total += size
            kept.append(key)
    META["gguf_kept_in_output"] = kept
    META["gguf_output_bytes"] = total
    log("kept in /kaggle/working/gguf:", kept, total, "bytes")

    # ---------------------------------------------------------------- 6. llama-completion
    n_pred = int(decoding["max_tokens"])
    samples = []
    rate_rows = []
    for qtype in [q for q in CONFIG["infer_quants"] if q in quants]:
        with Step(f"infer_{qtype}"):
            for it in items:
                pfile = TMP / f"prompt_{it['id']}.txt"
                pfile.write_text(it["text"], encoding="utf-8")
                cmd = [str(bin_dir / ("llama-completion")), "-m", str(quants[qtype]),
                       "-f", str(pfile), "-n", str(n_pred), "-c", "0", "--no-escape", "--temp", "0",
                       "-no-cnv", "--no-display-prompt", "-t", str(nproc), "-s", "479"]
                t = time.time()
                rc, so, se = run(cmd, check=False, env=llama_env, timeout=1800)
                wall = time.time() - t
                raw = so.replace(" [end of text]", "").strip()
                # "eval time = X ms / N runs (..., Y tokens per second)"; skip "prompt eval time"
                gen_tps = prompt_tps = n_gen = None
                for line in se.splitlines():
                    m = re.search(r"(prompt )?eval time =\s+([\d.]+) ms /\s+(\d+) (?:runs|tokens)"
                                  r".*?([\d.]+) tokens per second", line)
                    if m:
                        if m.group(1):
                            prompt_tps = float(m.group(4))
                        else:
                            gen_tps = float(m.group(4))
                            n_gen = int(m.group(3))
                parsed, perr = parse_model_output(raw)
                gold = gold_from_row(it["row"])
                rec = {
                    "id": it["id"], "quant": qtype, "returncode": rc, "raw": raw,
                    "wall_s": round(wall, 1), "gen_tokens": n_gen, "gen_tokens_per_s": gen_tps,
                    "prompt_tokens_per_s": prompt_tps,
                    "has_brace": "{" in raw,
                    "json_schema_valid": parsed is not None,
                    "parse_error": perr,
                    "pred_status": str(parsed.status) if parsed is not None else None,
                    "gold_status": str(gold.status),
                    "hf_prefix": hf_outputs.get(it["id"]),
                }
                if rec["hf_prefix"] is not None:
                    a = rec["hf_prefix"].strip()
                    rec["hf_prefix_match"] = bool(a) and raw.startswith(a[: max(8, len(a) - 8)])
                samples.append(rec)
                rate_rows.append(rec)
                log(qtype, it["id"], "tok/s", gen_tps, "valid", rec["json_schema_valid"],
                    "raw:", raw[:200].replace("\n", " "))
    (OUT / "sample_outputs.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in samples) + "\n", encoding="utf-8"
    )
    summary = {}
    for qtype in CONFIG["infer_quants"]:
        rows = [r for r in rate_rows if r["quant"] == qtype]
        rates = [r["gen_tokens_per_s"] for r in rows if r["gen_tokens_per_s"]]
        summary[qtype] = {
            "n": len(rows),
            "valid_json_schema": sum(1 for r in rows if r["json_schema_valid"]),
            "has_brace": sum(1 for r in rows if r["has_brace"]),
            "mean_gen_tokens_per_s": round(sum(rates) / len(rates), 2) if rates else None,
            "status_matches_gold": sum(1 for r in rows if r["pred_status"] == r["gold_status"]),
        }
    META["inference_summary"] = summary
    log("inference summary", summary)
    log("all done")
    save_meta()


try:
    main()
except BaseException as exc:  # keep partial outputs and the reason
    import traceback

    META["errors"].append("".join(traceback.format_exception(exc))[-4000:])
    save_meta()
    raise
'''

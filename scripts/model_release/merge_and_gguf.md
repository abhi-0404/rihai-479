# Merged weights and the Q4_K_M GGUF

The adapter in this folder is a LoRA (rank 32, alpha 64) on `Qwen/Qwen3.5-4B`. Two ready-to-run
versions are produced from it on Kaggle, because the laptop has no GPU and no room for the
full-size model. Nothing here needs the laptop to hold torch, transformers or llama.cpp.

Status: the GGUF files of the final adapter (v2inv) were exported from the merged v2inv model
with llama.cpp b12774 and are in the `gguf/` folder of the Hugging Face repository:

| File | Size | sha256 |
|---|---|---|
| `gguf/rihai-479-q4_k_m.gguf` (Q4_K_M) | [[Q4_BYTES]] bytes | `[[Q4_SHA256]]` |
| `gguf/rihai-479-q8_0.gguf` (Q8_0) | [[Q8_BYTES]] bytes | `[[Q8_SHA256]]` |

The merged float16 safetensors are not released; only the adapter and the GGUF files are.
GGUF accuracy (right decision) on the [[MESSY3_N]] hardest notes (messy3): [[GGUF_ACCURACY]].

## What the export kernel does

Source: `rihai/export/kaggle_export_template.py` (rendered by `rihai kaggle export`). It runs as a
private Kaggle CPU session with internet on:

1. Finds the staged inputs (code zip, bench file, adapter tarball) under `/kaggle/input`.
2. Checks that transformers knows Qwen3.5, installs `peft` if missing, adds `sentencepiece` and
   `gguf`, and removes Kaggle's old `torchao` (it breaks current peft; it is not used).
3. Loads the base model on CPU (float16, float32 as fallback). The AutoScientist adapter keys read
   `base_model.model.model.language_model.layers.N...` (it was trained on the multimodal wrapper
   `Qwen3_5ForConditionalGeneration`), so the kernel picks `AutoModelForImageTextToText` when it
   sees `.language_model.` in the keys. Without the matching class, peft attaches nothing and the
   merge would silently change nothing.
4. Checks the adapter really loaded: the sum of `|lora_B|` must be greater than zero and no module
   may be all zero. (The v2 export measured 128 modules and a sum of 14,810.8.)
5. `merge_and_unload()`, saves float16 safetensors (about 9.1 GB) plus the tokenizer.
6. Downloads llama.cpp release `b12774` (source for `convert_hf_to_gguf.py`, prebuilt Ubuntu
   binaries, cmake as fallback), converts to GGUF f16 and quantizes to Q4_K_M and Q8_0.
7. Runs `llama-completion` on a few dev notes with the project prompt and the chat template
   (thinking off, greedy), records tokens per second and whether the JSON parses.

## Commands

```bash
# 1. stage the adapter and the code on Kaggle (private dataset, needs `kaggle` login)
uv run --offline rihai kaggle stage --split dev --adapter v2inv=runs/autoscientist/v2inv_qwen35_4b/best.tgz

# 2. push the private CPU export kernel (merge + GGUF + 3 sample notes)
uv run --offline rihai kaggle export --adapter v2inv --model Qwen/Qwen3.5-4B --name 4b-v2inv

# 3. wait, then fetch the small outputs (run_meta.json, sample_outputs.jsonl, logs)
uv run --offline rihai kaggle status rihai-export-4b-v2inv --wait
uv run --offline rihai kaggle fetch-export rihai-export-4b-v2inv --gguf
```

The merged weights are saved under `/kaggle/tmp/merged` (not in the kernel output, to stay inside
the output size limit); the Q4_K_M and Q8_0 files are copied to `/kaggle/working/gguf/` as
`rihai-479-q4_k_m.gguf` and `rihai-479-q8_0.gguf`. The merged float16 weights stay in the
Kaggle session and are not published.

## Run the GGUF on a laptop (CPU)

```bash
llama-server -m rihai-479-q8_0.gguf -c 4096 -t 8 --port 8080
# prompt = project INSTRUCTION + note, wrapped in the Qwen chat template with thinking off
```

Speed: [[LAPTOP_SPEED]]

## Use the adapter without merging

`inference_example.py` loads the base model and this adapter with `peft` and needs no merge.
The adapter files here already use the text-only key names (`model.layers.N...`), so
`AutoModelForCausalLM` accepts them; `build_model_release.py` made that rename and checked the
`lora_B` weights are not zero.

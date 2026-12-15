# Adaption platform API: what we use, what it costs, what is unknown

Written 2026-11-25 by the Platform Integrator. Sources: docs.adaptionlabs.ai pages (cited inline) and the installed SDK source (`adaption` 0.19.0, read directly from `.venv\Lib\site-packages\adaption`, which is the ground truth for signatures). No real API call has been made (no key yet). Everything marked VERIFIED was read in the docs or SDK source; UNVERIFIED means it needs a first real call or an AMA answer.

## 1. Package, install, auth

| Item | Value | Status |
|---|---|---|
| PyPI package | `adaption` (official, Apache-2.0, "The official Python library for the adaption API") | VERIFIED (pypi.org/pypi/adaption/json) |
| Version pinned here | 0.19.0 (released 2026-11-05; 23 releases since 0.1.0 on 2026-04-08, SemVer with possible breaking minors) | VERIFIED |
| Python | >=3.9 (our project: >=3.11,<3.13) | VERIFIED |
| Install (project) | `uv add adaption` (was not in the uv cache, so it downloaded once; pyproject now has `adaption>=0.19.0`) | DONE |
| Transitive deps added | anyio, certifi, distro, h11, httpcore, httpx 0.28.1, idna, sniffio | VERIFIED (uv output) |
| Docs install line | `pip install adaption` (docs.adaptionlabs.ai/api); we use uv instead | VERIFIED |
| Auth env var | `ADAPTION_API_KEY` (also optional `ADAPTION_BASE_URL`, `ADAPTION_LOG=info\|debug`, `ADAPTION_CUSTOM_HEADERS`) | VERIFIED |
| Key creation | adaptionlabs.ai/app/auth, then Settings, API keys tab (adaptionlabs.ai/app/settings). Shown once. Key format in docs: `pt_live_...` | VERIFIED (docs.adaptionlabs.ai/introduction/getting-started/) |
| Base URL | `https://api.prod.adaptionlabs.ai` (SDK default) | VERIFIED (SDK source) |
| Clients | `Adaption` (sync), `AsyncAdaption`. Same surface. | VERIFIED |
| SDK defaults | timeout 60 s (connect 5 s), `max_retries=2` with exponential backoff on connection errors, 408, 409, 429, 5xx | VERIFIED (docs.adaptionlabs.ai/api/python, `_constants.py`) |
| Exceptions | `APIError`, `APIConnectionError`, `APITimeoutError`, `APIStatusError` (+ `BadRequestError` 400, `AuthenticationError` 401, `PermissionDeniedError` 403, `NotFoundError` 404, `ConflictError` 409, `UnprocessableEntityError` 422, `RateLimitError` 429, `InternalServerError` 5xx), `PollTimeout`/`DatasetTimeout`/`TrainingTimeout` | VERIFIED |

`.env.example` already lists `ADAPTION_API_KEY=`. `rihai/adaption/client.py` loads a project-root `.env` itself (never overriding real env vars) and never prints the key.

## 2. Product map (names in the challenge vs names in the API)

The challenge page names Forge, Blueprint, Expand, Invent. The API has no method called blueprint or forge. Mapping (from the docs and SDK docstrings):

| Challenge name | What it is in the API | Calls |
|---|---|---|
| Adaptive Data (adapt) | Rewrites and improves the rows already in a dataset; row count unchanged (except dedup shrink, and rows added by translate/localize/expand passed in the same call) | `datasets.adapt` |
| Blueprint | A freeform system prompt injected for every generated completion, plus length, safety and grounding controls. It is a field, not a call. | `datasets.adapt(brand_controls={"blueprint": "...", "length": ..., "safety_categories": [...], "hallucination_mitigation": bool})` |
| Recipes | prompt_rephrase, deduplication, reasoning_traces toggles | `adapt(recipe_specification={"recipes": {...}})` |
| Expand | Add rows: `similar_rows` (generated in the dataset's style), `domain_rows` and `general_rows` (retrieved from Adaption's curated pool) | `datasets.augment(...)` as a new dataset, or `adapt(expand={...})` |
| Translate | Sampled rows copied into other languages, up to 242, ISO 639-1 | `datasets.translate(sample_rate, languages)` or `adapt(translate={...})` |
| Localize | Sampled rows adapted to country plus language pairs | `datasets.localize(sample_rate, pairs)` or `adapt(localize={...})` |
| Forge | Document extraction: PDF, DOCX, PPTX, XLSX, HTML, ZIP, TXT into rows, per document or per page. Docs only link a blog post; mechanism is `launch_preprocessing`. | `datasets.upload_file`, `get_preprocessing_credits`, `launch_preprocessing` |
| Invent a Dataset | Zero-seed generation from a prompt or domain taxonomy, 200 to 20,000 rows (plan cap applies) | `datasets.invent`, `datasets.invent_domains` |
| Extend trajectories | Adds a generated next user turn to conversations | `datasets.extend_trajectories` (not used by us) |
| Combine | Merge datasets | `datasets.combine.create` |
| Grading | Before and after quality score 0-10, letter grade A-E, percentile, improvement percent | `datasets.get_evaluation`, `Dataset.evaluation_summary`, `wait_for_evaluation` |
| AutoScientist | Augment, train (SFT or DPO, LoRA or full), evaluate against target win rate, revise, loop | `autoscientist.*` |
| Visualize | Web app feature only. No API method found in the SDK or API reference, no credit cost documented. | UNVERIFIED, use the app |

## 3. Calls we will use, with signatures (SDK 0.19.0) and our pipeline examples

All examples go through our wrapper `rihai.adaption.client.AdaptionClient`, which wraps `adaption.Adaption`, logs to `runs/credits.csv`, retries transient errors with exponential backoff, and attaches one idempotency key per logical call. Use `dry_run=True` to record a request without sending it.

```python
from rihai.adaption.client import AdaptionClient
ac = AdaptionClient()                 # reads ADAPTION_API_KEY (env or .env)
ac_dry = AdaptionClient(dry_run=True) # records requests only, sends nothing, needs no key
```

### 3.1 Create a dataset from our records

```python
# Local file (csv, json, jsonl, parquet, pdf, docx, pptx, xlsx, html, zip, txt)
up = ac.upload_file("data/seed/records.jsonl", name="rihai-batch-1")      # processing_mode default "adapt"
ds = up.dataset_id
st = ac.wait_for_dataset(ds)          # statuses: pending, running, awaiting_input, succeeded, failed
```
- `datasets.upload_file(path, *, name=None, processing_mode=None, column_mapping=None) -> UploadCompleteByIDResponse`. `processing_mode="raw"` plus `column_mapping={"prompt": "...", "completion": "..."}` skips adaptation and makes the file trainable as is (docs: autoscientist/run-on-non-adapted-data/). Raw means no Adaptive Data credits and no platform augmentation of text rows.
- `datasets.create(source={"url": ...})` imports from HuggingFace, Kaggle (Kaggle credentials must first be registered in Adaption), Google Sheets or a public S3/GCS file. Returns `dataset_id`, `status`.
- A freshly uploaded tabular dataset in adapt mode reports `awaiting_input` until `adapt` is called.
- `datasets.wait_for_completion(dataset_id, *, initial_interval=2, max_interval=30, backoff_factor=2, timeout=3600)` returns `DatasetGetStatusResponse` (`status`, `row_count`, `progress`, `error_data`). On timeout raises `DatasetTimeout`; the job keeps running.

### 3.2 Estimate, then adapt (Blueprint narratives)

```python
mapping = {"prompt": "record_text", "completion": "gold_text"}   # or prompt + context=[...]
bp = ("Write a first-person lock-up narrative for an under-trial in plain English. "
      "State every fact in the record exactly. Add no sections, dates or names not in the record.")
kw = dict(
    column_mapping=mapping,
    brand_controls={"blueprint": bp, "length": "concise"},
    recipe_specification={"recipes": {"deduplication": False, "prompt_rephrase": False}},
    job_specification={"max_rows": 500},
)
credits = ac.estimate("adapt", ds, **kw)      # logs adapt_estimate row; sends estimate=True
run = ac.adapt(ds, **kw)                      # logs adapt row; run.run_id
st = ac.wait_for_dataset(ds)
ac.download_dataset(ds, "data/adapted/batch1.jsonl", file_format="jsonl")
```
- Signature: `datasets.adapt(dataset_id, *, column_mapping, recipe_specification, job_specification, brand_controls, training_type, estimate, translate, localize, expand, language_expansion) -> DatasetAdaptResponse(run_id, estimated_minutes, estimated_credits_consumed, estimate, multimodal_pricing_applied, credit_multiplier)`. Camel-case aliases on the wire, snake_case attributes in Python.
- `column_mapping` modes: prompt mode (`prompt`, optional `completion`, optional `context` list), `chat` mode (exclusive), or `universal_prompt` (needs `context` or an `image` column). `column_mapping` is optional for estimates, required for a real run.
- `training_type`: `"instruction_dataset"` (default, SFT prompt/completion) or `"preference_pairs"` (chosen/rejected for DPO).
- `job_specification`: `max_rows` (random sample for text), `idempotency_key` (our wrapper injects one so a retried launch cannot bill twice).
- `brand_controls.safety_categories`: any of `violence, self_harm, harassment, hate, sexual`; all five are scored whenever the list is non-empty; rows are annotated, not removed.
- `hallucination_mitigation=True` enables web-search grounding (text only), can raise credits and latency. We should leave it off: it conflicts with a closed-world rule dataset.
- Output columns per the Invent/adapt docs: `original_prompt`, `original_completion`, `enhanced_prompt`, `enhanced_completion`. The real adapt export differs, see the next bullet.
- VERIFIED on the 500-row probe (Nov 26, `data/probe/probe500_adapted.jsonl`, blueprint `BLUEPRINT`): the adapt export has the columns `prompt`, `completion`, `enhanced_prompt`, `enhanced_completion`, `id`. The `id` column we uploaded comes back unchanged, so rows join to `data/gen/train.jsonl` by `id`. The rewritten case note is in `enhanced_completion`, not in `enhanced_prompt` (`enhanced_prompt` is None for every row), even though we had put the note in `prompt` and the gold JSON in `completion`. Of 500 rows: 453 came back as a rewritten note, 46 were copied unchanged and 1 came back as the gold JSON pasted in front of a note. Adaption improves the completion column, so the rewrite lands there. Details and error counts: `docs/FIDELITY_REPORT.md`.
- Upload design that follows from it (layout v2, NOT yet run on the platform): `prompt` = a short style instruction plus the original note (`Style: PLV visit note. Same language and script.` + blank line + note), `completion` = the original note. Then `enhanced_completion` is the rewrite of the note, the gold JSON never enters the rewrite (it stays in `data/gen/train.jsonl`, joined by `id`; this also removes the JSON leak), and the style instruction rotates over four layouts per row. `scripts/week1_probe.py prepare_v2` writes it to `data/probe/probe500_v2.jsonl`, and `BLUEPRINT_V2` in the same file is the matching blueprint. Read the note from `enhanced_completion`, fall back to `enhanced_prompt`, drop rows where it equals the original (about 9 percent) or starts with `{"offences"`. To be confirmed by the next paid run (est. 5 credits for 500 rows): that the rewrite really lands in `enhanced_completion` with this layout.
- IMPORTANT caveat for our design: adapt "improves the rows already in the dataset without changing how many there are". So Blueprint cannot turn 1 structured record into 3 narrative styles by itself. For 3 styles either upload each record 3 times with a different style hint in the prompt column, or run adapt 3 times with 3 blueprints on the same upload, or use `expand`/`similar_rows` (generates in dataset style, less controllable).
- Dedup: "exact duplicate rows are removed after sampling" so output can be below `max_rows`. Keep `deduplication` off if rows must be 1:1 with records.

### 3.3 Translate and Localize (Devanagari, Roman Hindi, UP/Bihar register)

```python
est = ac.estimate("translate", ds, sample_rate=1.0, languages=["hi"])
resp = ac.translate(ds, sample_rate=1.0, languages=["hi"])          # new dataset: resp.dataset_id
loc_est = ac.estimate("localize", ds, sample_rate=0.5, pairs=[{"country": "IN", "language": "hi"}])
loc = ac.localize(ds, sample_rate=0.5, pairs=[{"country": "IN", "language": "hi"}])
ac.wait_for_dataset(resp.dataset_id)
```
- `datasets.translate(dataset_id, *, sample_rate, languages, estimate, idempotency_key) -> DatasetTranslateResponse(dataset_id, status, estimated_credits_consumed, estimate, estimated_new_rows)`. Output dataset = source rows + translated rows. `sample_rate` in 0.01 to 1. Output rows = input x (1 + sample_rate x languages). Billed on output rows (docs: adaptive-data/expand-data/).
- `datasets.localize(dataset_id, *, sample_rate, pairs=[{"country": ISO-3166 alpha-2, "language": ISO 639-1 (optionally script subtag)}], ...)`. Unsupported pairs return 400 before anything is created.
- Result columns: `target_language`, `target_language_code`, `translation_join_id` (links a source row to its variants; preserved by combine).
- Roman Hindi (hi-Latn) support: UNVERIFIED. The supported-pair list is only visible through 400 errors or the app. Test with `estimate=True` (free) first; the 400 message lists supported samples. Marathi (`mr`) is expected to be a valid ISO 639-1 target but is not planned for the platform.
- The same translate/localize/expand blocks can be passed inside `adapt(...)` in one run. Passing any of them sets the whole selection for that run (unlisted modes are switched off, including dashboard-saved ones).

### 3.4 Expand / augment

```python
q = ac.estimate("augment", ds, domain_rows=3000, general_rows=1000, similar_rows=500)
aug = ac.augment(ds, domain_rows=3000, general_rows=1000, similar_rows=500)   # new dataset
```
- `datasets.augment(dataset_id, *, domain_rows, general_rows, similar_rows, fill_to_recommended, training_type, estimate, idempotency_key) -> DatasetAugmentResponse`. Omit both row counts to get the recommended fill and its cost as a quote. Not for image datasets.
- Cost: `similar_rows` billed at the pool-row rate on rows actually delivered; `Expand` inside `adapt` costs "1 credit per 100 rows, rounded up, on top of the adaptation" (SDK docstring). Expand may be gated per organisation (400 if not enabled).

### 3.5 Forge (documents to rows) for BNSS 479 text and MHA advisories

```python
up = ac.upload_file("data/rules/bnss_479.pdf", name="bnss-479")      # pdf/docx/pptx/xlsx/html/zip/txt
ac.wait_for_dataset(up.dataset_id)                                    # may stop at awaiting_input
q = ac.get_preprocessing_credits(up.dataset_id)                       # poll until q.is_final
ac.launch_preprocessing(up.dataset_id, preprocessing_mode="per_page") # or per_document
ac.wait_for_dataset(up.dataset_id)                                    # then adapt as in 3.2
```
- `get_preprocessing_credits(dataset_id, *, pages_to_process, documents_to_process) -> {availableCredits, extractionCost, totalPages, totalDocuments, completedDocuments, isFinal, insufficientCredits}`.
- `launch_preprocessing(dataset_id, *, pages_to_process, documents_to_process, preprocessing_mode) -> {dataset_id, status, credits_escrowed, pages_to_process, documents_selected, documents_total}`. Credits are escrowed from the page count. Per-page rate: not documented.
- This is also the cheapest documented way to read the team's credit balance (`availableCredits`, UNVERIFIED for non-document datasets). `AdaptionClient.snapshot_balance(dataset_id)` writes it to the ledger.
- Alternative for rule text: skip Forge and upload the rule paragraphs as a CSV (prompt = section text, completion = explanation) to save credits.

### 3.6 Invent (zero-seed, optional)

```python
q = ac.invent(dataset_prompt="...", rows=200, estimate=True)   # q.estimated_credits, q.available_credits
```
- `datasets.invent(*, name, training_type, domains, subdomains, rows, translate, localize, dataset_prompt, prompt, estimate, idempotency_key) -> DatasetInventResponse(id, status, estimated_credits, available_credits, ...)`. `dataset_prompt` max 10,000 chars. `rows` capped by plan per launch (number not documented). Pricing "still provisional".
- `invent(estimate=True)` is the only documented call that returns `available_credits` together with a quote, so it doubles as a balance probe. Our wrapper logs `balance_after` from it automatically.

### 3.7 Evaluate (grading)

```python
ev = ac.get_evaluation(ds)     # ev.status, ev.quality.score_before / score_after / grade_before / grade_after / improvement_percent
```
- Also `Dataset.evaluation_summary` from `datasets.get`. Evaluation statuses: pending, running, succeeded, failed, skipped. Cost: not documented (assumed included in adapt). Quality dimensions are not documented.
- `datasets.custom_evals.create/list/get` exist (nav only, docs undocumented). Not planned.

### 3.8 AutoScientist

```python
models = ac.list_models()                                  # ids, sizes, methods, training_types, train_with_reasoning
hp = ac.recommend_hyperparams(ds, model="<id>", augmentation_domain_rows=0, augmentation_general_rows=0)
run = ac.autoscientist_create(
    ds, model="<id from list_models>", training_method="instruction",
    max_iterations=3, target_win_rate=0.7,
    augmentation_domain_rows=0, augmentation_general_rows=2000,
    note="main run, Gemma 3 4B",
)
final = ac.autoscientist_wait(run.id)                      # statuses: pending, running, succeeded, failed, cancelled
assert final.status == "succeeded" and final.download_available
print(final.best_win_rate, final.best_hyperparams)
ac.autoscientist_download(final.id, "runs/checkpoints/main.tgz")   # best iteration, not necessarily the last
```
- `autoscientist.create(*, dataset_id, model, training_method ("instruction"|"alignment"), data_format ("chat"|"instruction"), column_mapping, hyperparams, augmentation_domain_rows, augmentation_general_rows, idempotency_key, voucher, max_iterations, target_win_rate) -> AutoscientistRun`.
- `max_iterations`: docs say 1 to 5, default currently 3. `target_win_rate`: more than 0.5 up to 1; default 0.7 for small, 0.8 for larger models.
- `hyperparams` (override, not advised): `training_type` lora|full, `n_epochs` 1-5, `learning_rate` 1e-6 to 5e-4, `batch_size` "max"|int, `lora_r` power of 2 up to 64, `lora_alpha` 1x or 2x r, `lora_dropout`, `lora_trainable_modules`, scheduler fields, `warmup_ratio`, `max_grad_norm`, `weight_decay`, `train_on_inputs`, DPO: `dpo_beta` 0.05-0.9, `rpo_alpha`, `simpo_gamma`.
- Default is LoRA unless the model lists `full` and the recipe picks it. Full fine-tune is supported on Gemma 3 4B, Gemma 4 31B text, Llama 3.3 70B, Llama 3.2 3B, Mixtral 8x7B (docs, 01-challenge-intel s2). `list_models()` is the live source.
- Minimums: SFT 1,000 effective rows (including augmentation), DPO 12,000 effective pairs, some models 10,000. Augmentation rows are additional, not a resample. `alignment` on a non-preference dataset silently downgrades to `instruction`: read back `run.training_method`.
- Succeeded means target reached OR max_iterations used. Always compare `best_win_rate` to `target_win_rate`. `run.error` explains a failure.
- Polling: `wait_for_completion` backs off 10 s to 60 s, 4 h default timeout, `TrainingTimeout` leaves the run going.
- `cancel(run_id)` can return 409 during the SFT to DPO handoff.
- Download: `with client.autoscientist.with_streaming_response.download(run.id) as r: r.stream_to_file("best-checkpoint.tgz")`. Typical LoRA tar contents: `adapter_config.json`, `adapter_model.safetensors`, `tokenizer.json`, `trainer_state.json`. Merged weights are not documented. Hugging Face upload is manual. Weight licence and artifact expiry: not documented.
- Raw (non-adapted) path: upload with `processing_mode="raw"` then `autoscientist.create`. Do NOT call `adapt` in that path.
- Judge, eval-set construction and win-rate method are not documented. The in-app win rate is noisy (about 2.75 points pooled SD per a self-reported past-winner study, UNVERIFIED): add our own held-out eval.

## 4. What consumes credits (and what does not)

| Call | Consumes credits? | How priced | Quote available? |
|---|---|---|---|
| `datasets.adapt` | Yes, reserved at launch | Per output row; text rate not published. Image context in a mapped column: 10 credits per 100 rows (1-100 rows cost 10). Hallucination mitigation raises it. Final row count may be below estimate (dedup). | Yes: `estimate=True` returns `estimated_credits_consumed` and `estimatedMinutes` |
| `adapt` with `expand` | Yes | +1 credit per 100 rows per block, rounded up | In the same estimate |
| `adapt` with translate/localize | Yes | Billed on output rows (input x (1 + rate x targets)) | In the same estimate |
| `datasets.augment` | Yes | Billed on rows retrieved; similar rows billed on rows actually generated | Yes |
| `datasets.translate`, `localize` | Yes | Output rows | Yes |
| `datasets.invent` | Yes | Post-expansion row count; "provisional" | Yes (`estimated_credits`, also `available_credits`) |
| `launch_preprocessing` (Forge) | Yes, escrowed | Per page | Yes: `get_preprocessing_credits` |
| `autoscientist.create` | Presumably yes, plus augmentation rows | NOT documented | NO documented estimate flag. `recommend_hyperparams` sizes the recipe but returns no credits field. `voucher` param exists. |
| Evaluation, status, get, list, download, cancel | Not documented as charged (assume free) | | |
| Failed runs | UNKNOWN. Docs say download of a failed run returns partial rows; billing of failed runs is not stated. | | |
| Idempotent replay | No: replays charge zero (SDK docstring) | | |

Credits persist on the org balance; monthly credits are added on top and nothing expires (FAQ, docs.adaptionlabs.ai/resources/faq/). Sign-up grant per the challenge page: 1,000 + 250 credits, bonus credits for social posts and weekly challenges (challenge page).

### Reading the balance
There is no dedicated "get balance" method in SDK 0.19.0. Balance appears in: `invent(estimate=True).available_credits`, `get_preprocessing_credits(...).availableCredits`, and the web app. No response of `adapt`, `augment` or `autoscientist` carries actual credits consumed. So `actual_credits` in `runs/credits.csv` is filled only by launch_preprocessing (`credits_escrowed`); for everything else compute the actual as the difference between consecutive `balance_after` snapshots (take a snapshot before and after each billable step with `AdaptionClient.snapshot_balance(dataset_id)`).

## 5. Tokens vs credits (weekly challenge)

Weekly winners are decided in three windows (Nov 23-28, Nov 29-Dec 5, Dec 6-12), by "highest Adaption credit usage (the page also says number of tokens utilised)" plus a LinkedIn post (challenge page).

What the SDK and docs say:
- UNVERIFIED how tokens are counted for the weekly challenge. No documented token meter exists for Adaptive Data or AutoScientist. None of `DatasetAdaptResponse`, `AutoscientistRun`, `Dataset`, `DatasetGetStatusResponse` has a token field.
- The only token fields in the SDK are for the inference API: `responses.create(...)` returns `usage.input_tokens / output_tokens / total_tokens`, and `autoscientist.list_models()` reports `context_length` in tokens. The inference API (Responses, Chat Completions, `GET /models`, `GET /tools`) is a separate product ("Inference Stacks").
- Practical reading: tokens are most likely tracked server side as part of the credit meter for data generation (credits are billed per output row, each row being generated text). The visible, auditable proxy we can log is credits (estimated and balance deltas).
- Our ledger has a `tokens` column. The wrapper fills it only when a response carries `usage.total_tokens`; otherwise it stays blank. Do not invent token numbers.
- Action items: (1) after the first real run, check the web app usage page for a token counter and note the units; (2) ask in Discord or the Dec 3 AMA: "does the weekly challenge count credits consumed or tokens, and from which products (Adaptive Data, AutoScientist, Responses API)?"; (3) the wrapper's ledger gives us timestamps to prove usage per window.
- Budget conflict: the window Nov 23-28 ends in 3 days and our plan only starts real spend Nov 26-27 and keeps a reserve. Spending credits just to win a weekly prize competes with the 1,250 credit plan (PROJECT_PLAN s3.3). Any cheap real work done in the window (the 40-credit fidelity probe, estimates are free and may not count) is the sensible overlap. Needs a decision from the lead.

## 6. Rate limits, quotas, FAQ gaps (UNKNOWN)

- No documented rate limits. SDK handles 429 as `RateLimitError` and retries (our wrapper honours `Retry-After`, backs off 1, 2, 4 s, up to 4 attempts).
- Per-launch row caps (invent `rows`, `similar_rows`) depend on plan, numbers not published; over-cap requests return 400 with the limit in the body.
- Max file size, max concurrent runs, run duration, artifact retention, weight licence, data retention: not documented. FAQ points to terms-of-service, privacy policy and support@adaptionlabs.ai; Discord https://discord.gg/sHhG8kwVav for API help.
- Billing questions: support@adaptionlabs.ai.

## 7. Unknowns to resolve with the first real calls (Nov 26)

1. Per-row adapt credit for our rows; whether Blueprint-only runs cost the same as recipe runs (use `estimate=True`, free).
2. Whether `estimate=True` itself consumes credits or counts toward the weekly metric.
3. AutoScientist credit cost and any pre-launch quote; does a failed or cancelled run refund escrow.
4. Hindi Roman script (`hi-Latn`) as a translate or localize target; supported country/language pairs including IN with `hi`, `mr`, `bn`.
5. Exact adapt export columns and whether `enhanced_prompt` / `enhanced_completion` preserve our structured facts.
6. Win-rate judge and eval split; whether our own held-out items can be supplied (custom evals API exists, undocumented).
7. Merged-weight download and licence; HF/Kaggle export link (`datasets.get_export_links` covers datasets only).
8. Tokens accounting (section 5).
9. Visualize API availability.

## 8. Doc and source URLs

- Docs home and nav: https://docs.adaptionlabs.ai
- Getting started and keys: https://docs.adaptionlabs.ai/introduction/getting-started/
- Adaptive Data quickstart: https://docs.adaptionlabs.ai/adaptive-data-quickstart/
- AutoScientist quickstart: https://docs.adaptionlabs.ai/autoscientist-quickstart/
- Configure Adaptive Data (Blueprint, recipes, max_rows, credits): https://docs.adaptionlabs.ai/adaptive-data/configure-adaptive-data/
- Expand, translate, localize: https://docs.adaptionlabs.ai/adaptive-data/expand-data/
- Invent: https://docs.adaptionlabs.ai/adaptive-data/invent-a-dataset/
- Evaluate dataset quality: https://docs.adaptionlabs.ai/adaptive-data/evaluate-dataset-quality/
- Unstructured documents runbook (Forge): https://docs.adaptionlabs.ai/runbooks/processing-unstructured-documents/
- AutoScientist overview, running, augmentation, hyperparameters, download, raw data: https://docs.adaptionlabs.ai/autoscientist/overview/ , /autoscientist/running-autoscientist/ , /autoscientist/data-augmentation/ , /autoscientist/recommended-hyperparameters/ , /autoscientist/download-the-model/ , /autoscientist/run-on-non-adapted-data/
- Supported models: https://docs.adaptionlabs.ai/autoscientist/supported-models/
- API reference and Python SDK: https://docs.adaptionlabs.ai/api , https://docs.adaptionlabs.ai/api/python
- FAQ: https://docs.adaptionlabs.ai/resources/faq/ ; support: https://docs.adaptionlabs.ai/resources/support/
- SDK on PyPI: https://pypi.org/project/adaption/ ; source (repo URL differs between PyPI and docs): https://github.com/Numi-Labs/adaption-python , https://www.github.com/adaptionlabs/adaption-python
- Visualize blog (app only, no API mentioned): https://adaptionlabs.ai/blog/visualize

## 9. Our wrapper at a glance

- `rihai/adaption/client.py`: `AdaptionClient(dry_run, ledger, sdk, api_key, env_path, max_attempts=4, base_delay=1.0, ...)`; methods `estimate`, `create_dataset`, `upload_file`, `get_status`, `wait_for_dataset`, `get_dataset`, `get_evaluation`, `adapt`, `augment`, `translate`, `localize`, `invent`, `get_preprocessing_credits`, `launch_preprocessing`, `download_dataset`, `list_models`, `recommend_hyperparams`, `autoscientist_create/get/wait/cancel/download`, `snapshot_balance`.
- Retries: connection errors, timeouts, HTTP 408, 409, 429, 5xx. Never 400/401/403/404/422. SDK-level retries are disabled (`max_retries=0`) so each attempt is ours and visible.
- Idempotency keys are auto-added to `adapt` (inside `job_specification`), `augment`, `translate`, `localize`, `invent`, `autoscientist_create`, and reused across retries. Estimates carry none.
- Ledger: `rihai/adaption/ledger.py`, CSV columns `timestamp, operation, run_id, estimate_credits, actual_credits, tokens, balance_after, note`; plus `runs/adaption_calls.jsonl` with the redacted request and response. Failed calls are logged with `FAILED`. Dry runs are logged with `dry_run` in the note.
- Secrets: the key is scrubbed from ledger, JSONL, log messages and `repr`.

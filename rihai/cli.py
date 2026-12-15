"""Command line entry point: `rihai gen ...`, `rihai bench ...` (more are added as modules land)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Annotated

import typer

from rihai.gen.distractors import DEFAULT_DISTRACTOR_RATE

app = typer.Typer(help="Rihai-479 tools.", no_args_is_help=True, add_completion=False)
bench_app = typer.Typer(
    help="RihaiBench-479: build, freeze and verify the benchmark.",
    no_args_is_help=True,
    add_completion=False,
)
app.add_typer(bench_app, name="bench")
eval_app = typer.Typer(
    help="Score predictions (protocols E, R, P), compare arms, run the regex baseline.",
    no_args_is_help=True,
    add_completion=False,
)
app.add_typer(eval_app, name="eval")
kaggle_app = typer.Typer(
    help="Remote runs on Kaggle (private dataset and kernel): stage, run, export, status, fetch.",
    no_args_is_help=True,
    add_completion=False,
)
app.add_typer(kaggle_app, name="kaggle")


@app.callback()
def main() -> None:
    """Rihai-479: Section 479 BNSS screener, data generator and benchmark."""


@app.command()
def gen(
    split: Annotated[str, typer.Option(help="train, dev or test")] = "train",
    n: Annotated[int, typer.Option(help="number of rows")] = 1000,
    seed: Annotated[int, typer.Option(help="random seed")] = 479,
    out_dir: Annotated[Path, typer.Option(help="output directory")] = Path("data/gen"),
    adaption: Annotated[
        str, typer.Option(help="Adaption file format: jsonl, csv or both")
    ] = "both",
    sample: Annotated[
        int, typer.Option(help="also write a sample of this many rows (0 = none)")
    ] = 20,
    marathi: Annotated[bool, typer.Option(help="add Marathi rows (test split only)")] = False,
    include_id: Annotated[bool, typer.Option(help="keep an id column in the Adaption file")] = True,
    distractor_rate: Annotated[
        float, typer.Option(help="share of rows with at least one distractor fact (0 = none)")
    ] = DEFAULT_DISTRACTOR_RATE,
    insufficient_share: Annotated[
        float | None,
        typer.Option(
            help="share of INSUFFICIENT_INFO rows (default: the generator default, 0.10; "
            "docs/MISSING_FACTS.md recommends 0.20 for training)"
        ),
    ] = None,
) -> None:
    """Generate gold-labelled case notes: <out>/<split>.jsonl plus an Adaption-ready file."""
    from rihai.gen.export import (
        DEFAULT_LANGS,
        distribution,
        make_rows,
        pick_sample,
        write_adaption,
        write_jsonl,
    )

    if split not in ("train", "dev", "test"):
        raise typer.BadParameter("split must be train, dev or test")
    langs = (*DEFAULT_LANGS, "mr") if marathi else DEFAULT_LANGS
    mix = None
    if insufficient_share is not None:
        from rihai.gen.sampler import Mix

        if not 0.0 <= insufficient_share <= 1.0:
            raise typer.BadParameter("insufficient-share must be between 0 and 1")
        try:
            mix = Mix(insufficient=insufficient_share)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
    rows = make_rows(  # type: ignore[arg-type]
        n, split, seed, mix=mix, langs=langs, distractor_rate=distractor_rate
    )

    main_path = write_jsonl(out_dir / f"{split}.jsonl", rows)
    typer.echo(f"wrote {len(rows)} rows to {main_path}")
    for path in write_adaption(rows, out_dir / f"{split}_adaption", adaption, include_id):
        typer.echo(f"wrote Adaption file {path}")
    if sample > 0:
        sample_path = write_jsonl(out_dir / f"{split}_sample.jsonl", pick_sample(rows, sample))
        typer.echo(f"wrote {min(sample, len(rows))} sample rows to {sample_path}")

    typer.echo("distribution:")
    for name, counts in distribution(rows).items():
        total = sum(counts.values())
        cells = ", ".join(f"{k}={v} ({100 * v / total:.1f}%)" for k, v in sorted(counts.items()))
        typer.echo(f"  {name}: {cells}")


@app.command()
def demo(
    endpoint: Annotated[
        str | None,
        typer.Option(
            help="OpenAI-compatible base URL of the model, e.g. llama-server at "
            "http://127.0.0.1:8080/v1 (omit for facts-only use)"
        ),
    ] = None,
    model: Annotated[str, typer.Option(help="model name sent to the server")] = "default",
    port: Annotated[int, typer.Option(help="port for the demo page")] = 7860,
) -> None:
    """Start the demo page: single case, facts-only form and CSV batch."""
    from rihai.demo.app import launch

    launch(endpoint=endpoint, model=model, port=port)


@bench_app.command("build")
def bench_build_cmd(
    seed: Annotated[int, typer.Option(help="generator seed")] = 479,
    out_dir: Annotated[
        Path, typer.Option(help="scratch output directory (not the frozen one)")
    ] = Path("data/bench_build"),
    distractor_rate: Annotated[
        float, typer.Option(help="share of items with at least one distractor fact")
    ] = DEFAULT_DISTRACTOR_RATE,
) -> None:
    """Build every slice into a scratch directory (nothing is hashed or frozen)."""
    from rihai.bench.build import mix_summary
    from rihai.bench.freeze import build_slices, write_slice

    for name, rows in build_slices(seed, distractor_rate=distractor_rate).items():
        path = out_dir / f"{name}.jsonl"
        write_slice(path, rows)
        typer.echo(f"wrote {len(rows)} rows to {path}")
        for key, counts in mix_summary(rows).items():
            cells = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
            typer.echo(f"  {key}: {cells}")


@bench_app.command("freeze")
def bench_freeze_cmd(
    seed: Annotated[int, typer.Option(help="generator seed")] = 479,
    frozen_dir: Annotated[Path, typer.Option(help="output directory")] = Path("bench_frozen"),
    train_path: Annotated[Path, typer.Option(help="training JSONL for the dedup guard")] = Path(
        "data/gen/train.jsonl"
    ),
    distractor_rate: Annotated[
        float, typer.Option(help="share of items with at least one distractor fact")
    ] = DEFAULT_DISTRACTOR_RATE,
) -> None:
    """Build, dedup-check against training, write bench_frozen/ and its manifest (status draft)."""
    from rihai.bench.freeze import BenchIntegrityError, BenchLeakError, freeze

    try:
        manifest = freeze(frozen_dir, seed, train_path, distractor_rate=distractor_rate)
    except (BenchLeakError, BenchIntegrityError, FileNotFoundError) as exc:
        typer.echo(f"freeze failed: {exc}", err=True)
        raise typer.Exit(1) from exc
    for name, entry in manifest["files"].items():
        typer.echo(f"{name}: {entry['rows']} rows sha256 {entry['sha256']}")
    typer.echo(f"status {manifest['status']}, root sha256 {manifest['root_sha256']}")


@bench_app.command("real")
def bench_real_cmd(
    root: Annotated[Path, typer.Option(help="real-slice working directory")] = Path("data/real"),
    dry_run: Annotated[bool, typer.Option(help="build and report, write nothing")] = False,
) -> None:
    """Build the real-judgment add-on (data/real/real_slice.jsonl + real_manifest.json, draft)."""
    from rihai.bench.real_slice import RealSliceError, build_real_slice

    try:
        result = build_real_slice(root, write=not dry_run)
    except (RealSliceError, FileNotFoundError) as exc:
        typer.echo(f"real slice failed: {exc}", err=True)
        raise typer.Exit(1) from exc
    counts = result["manifest"]["counts"]
    typer.echo(
        f"two-pass extracted {counts['two_pass_extracted']}, kept {counts['agreed_and_in_scope']}"
    )
    for oid, reason in counts["dropped"].items():
        typer.echo(f"  dropped {oid}: {reason}")
    for key in ("engine_status", "engine_vs_court"):
        cells = ", ".join(f"{k}={v}" for k, v in sorted(counts[key].items()))
        typer.echo(f"{key}: {cells}")
    if not dry_run:
        entry = result["manifest"]["file"]
        typer.echo(f"{entry['path']}: {entry['rows']} rows sha256 {entry['sha256']} (draft)")


@bench_app.command("verify")
def bench_verify_cmd(
    frozen_dir: Annotated[Path, typer.Option(help="frozen benchmark directory")] = Path(
        "bench_frozen"
    ),
) -> None:
    """Check every frozen file against the manifest; exit code 1 on any mismatch."""
    from rihai.bench.verify_hash import main as verify_main

    code = verify_main([str(frozen_dir)])
    if code:
        raise typer.Exit(code)


@eval_app.command("score")
def eval_score_cmd(
    bench: Annotated[Path, typer.Option(help="bench JSONL (gold)")],
    pred: Annotated[Path, typer.Option(help="predictions JSONL: {id, raw}")],
    out_dir: Annotated[Path | None, typer.Option(help="write scores.json + per_item.jsonl")] = None,
    ground: Annotated[
        bool | None,
        typer.Option(
            "--ground/--no-ground",
            help="protocol P: null model facts the note does not support (default: off)",
        ),
    ] = None,
) -> None:
    """Score a predictions file under protocols E, R and P."""
    from rihai.eval.score import headline, score_files

    out = out_dir if out_dir is not None else pred.parent / f"{pred.stem}_scores"
    summary, _items = score_files(bench, pred, out, ground=ground)
    typer.echo(headline(summary))
    typer.echo(f"wrote {out / 'scores.json'} and {out / 'per_item.jsonl'}")


@eval_app.command("compare")
def eval_compare_cmd(
    pred_a: Annotated[Path, typer.Argument(help="predictions JSONL of arm A")],
    pred_b: Annotated[Path, typer.Argument(help="predictions JSONL of arm B")],
    bench: Annotated[Path, typer.Option(help="bench JSONL (gold)")],
    protocol: Annotated[str, typer.Option(help="E, R or P")] = "R",
    n_boot: Annotated[int, typer.Option(help="bootstrap resamples")] = 10_000,
    seed: Annotated[int, typer.Option(help="bootstrap seed")] = 479,
) -> None:
    """Paired bootstrap 95% CI and exact McNemar test of A against B under one protocol."""
    from rihai.eval.stats import compare_predictions

    res = compare_predictions(bench, pred_a, pred_b, protocol, n_boot=n_boot, seed=seed)
    typer.echo(
        f"{res['protocol']} {res['metric']}: A={res['acc_a']:.3f} B={res['acc_b']:.3f} "
        f"diff={res['diff']:+.3f} 95% CI [{res['ci_low']:+.3f}, {res['ci_high']:+.3f}] "
        f"(n={int(res['n'])})"
    )
    mc = res["mcnemar"]
    typer.echo(
        f"McNemar exact: A-only right={mc['b']}, B-only right={mc['c']}, p={mc['p_value']:.4g}"
    )


@eval_app.command("regex")
def eval_regex_cmd(
    bench: Annotated[Path, typer.Option(help="bench JSONL")],
    out: Annotated[Path, typer.Option(help="predictions JSONL to write")],
) -> None:
    """Run the regex-only baseline (no model) and write predictions for `rihai eval score`."""
    from rihai.eval.regex_baseline import run_regex_file

    preds = run_regex_file(bench, out)
    typer.echo(f"wrote {len(preds)} predictions to {out}")


def _kaggle_runner():
    from rihai.export.kaggle_runner import KaggleRunner, load_credentials, make_api

    user = load_credentials()
    return KaggleRunner(make_api(), user)


def _kaggle_guard(fn):
    from rihai.export.kaggle_runner import KaggleRunnerError

    try:
        return fn()
    except KaggleRunnerError as exc:
        typer.echo(f"kaggle: {exc}", err=True)
        raise typer.Exit(1) from exc


@kaggle_app.command("stage")
def kaggle_stage_cmd(
    split: Annotated[list[str], typer.Option(help="bench split(s) to upload, e.g. dev")] = [  # noqa: B006
        "dev"
    ],
    adapter: Annotated[
        list[str], typer.Option(help="NAME=PATH of an adapter tarball or folder (repeatable)")
    ] = [],  # noqa: B006
    upload: Annotated[bool, typer.Option(help="false = only build the staging folder")] = True,
    bench_dir: Annotated[
        Path | None,
        typer.Option(help="folder with <split>.jsonl (default bench_frozen), e.g. data/bench_dev"),
    ] = None,
) -> None:
    """Build the PRIVATE dataset <user>/rihai-eval-inputs (code, bench, adapters) and upload."""
    adapters: dict[str, Path] = {}
    for item in adapter:
        name, sep, path = item.partition("=")
        if not sep:
            raise typer.BadParameter("--adapter must look like NAME=PATH")
        adapters[name] = Path(path)

    def go():
        runner = _kaggle_runner()
        info = runner.stage(split, adapters, upload=upload, bench_dir=bench_dir)
        typer.echo(f"dataset {info['dataset']} (private): {info['action']} {info.get('status')}")
        for fname, meta in info["files"].items():
            typer.echo(f"  {fname}: {meta['bytes']} bytes")

    _kaggle_guard(go)


@kaggle_app.command("run")
def kaggle_run_cmd(
    model: Annotated[str, typer.Option(help="Hugging Face base model")] = "Qwen/Qwen3.5-2B",
    split: Annotated[str, typer.Option(help="staged bench split")] = "dev",
    arm: Annotated[
        list[str], typer.Option(help="zero_shot, few_shot (five_shot) or rule_in_prompt")
    ] = ["zero_shot"],  # noqa: B006
    variant: Annotated[
        list[str], typer.Option(help="base, or the NAME of a staged adapter (repeatable)")
    ] = ["base"],  # noqa: B006
    name: Annotated[str | None, typer.Option(help="job name; kernel is rihai-eval-<name>")] = None,
    limit: Annotated[int, typer.Option(help="first N items only (0 = all)")] = 0,
    dtype: Annotated[str, typer.Option(help="float16 (T4) or float32")] = "float16",
) -> None:
    """Push a PRIVATE T4 GPU kernel (internet on) that runs the arms and writes predictions."""
    def go():
        runner = _kaggle_runner()
        job = runner.run(model, split, arm, variant, name=name, limit=limit or None, dtype=dtype)
        typer.echo(f"pushed private kernel {job['kernel']} (job {job['slug']})")

    _kaggle_guard(go)


@kaggle_app.command("export")
def kaggle_export_cmd(
    adapter: Annotated[str, typer.Option(help="NAME of a staged adapter to merge")] = "smoke",
    model: Annotated[str, typer.Option(help="Hugging Face base model")] = "Qwen/Qwen3.5-2B",
    split: Annotated[str, typer.Option(help="staged bench split for the sample items")] = "dev",
    name: Annotated[str | None, typer.Option(help="job name; kernel rihai-export-<name>")] = None,
    items: Annotated[int, typer.Option(help="how many bench items to run through the GGUF")] = 3,
    dtype: Annotated[str, typer.Option(help="float16 or float32 for the merge on CPU")] = "float16",
) -> None:
    """Push a PRIVATE CPU kernel: merge the LoRA, convert to GGUF, quantize, run on a few items."""
    def go():
        runner = _kaggle_runner()
        job = runner.export(adapter, model, split, name=name, n_items=items, dtype=dtype)
        typer.echo(f"pushed private CPU kernel {job['kernel']} (job {job['slug']})")

    _kaggle_guard(go)


@kaggle_app.command("fetch-export")
def kaggle_fetch_export_cmd(
    job: Annotated[str, typer.Argument(help="export job name or slug")],
    out: Annotated[Path, typer.Option(help="export output root")] = Path("runs/export"),
    gguf: Annotated[bool, typer.Option(help="also download the (large) GGUF files")] = False,
) -> None:
    """Download the small export outputs (run_meta.json, sample outputs, logs) to runs/export/."""
    def go():
        runner = _kaggle_runner()
        for path in runner.fetch_export(job, out_root=out, include_gguf=gguf):
            typer.echo(f"wrote {path}")

    _kaggle_guard(go)


@kaggle_app.command("status")
def kaggle_status_cmd(
    job: Annotated[str, typer.Argument(help="job name or slug")],
    wait: Annotated[bool, typer.Option(help="poll until the kernel finishes")] = False,
    interval: Annotated[float, typer.Option(help="seconds between polls")] = 60.0,
    log: Annotated[bool, typer.Option(help="print the tail of the kernel log")] = False,
) -> None:
    """Kernel session status (queued, running, complete, error)."""
    def go():
        runner = _kaggle_runner()
        if wait:
            st = runner.wait(
                job,
                interval=interval,
                on_poll=lambda s: typer.echo(f"{time.strftime('%H:%M:%S')} {s['status']}"),
            )
        else:
            st = runner.status(job)
        typer.echo(f"{st['kernel']}: {st['status']}")
        if st["failure"]:
            typer.echo(f"failure: {st['failure']}")
        if log:
            typer.echo(runner.log(job)[-6000:])

    _kaggle_guard(go)


@kaggle_app.command("fetch")
def kaggle_fetch_cmd(
    job: Annotated[str, typer.Argument(help="job name or slug")],
    out: Annotated[Path, typer.Option(help="eval output root")] = Path("runs/eval"),
) -> None:
    """Download the kernel output into runs/eval/<model>/<arm>/<split>/predictions.jsonl."""
    def go():
        runner = _kaggle_runner()
        for path in runner.fetch(job, out_root=out):
            typer.echo(f"wrote {path}")

    _kaggle_guard(go)


if __name__ == "__main__":
    app()

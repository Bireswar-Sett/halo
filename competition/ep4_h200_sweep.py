#!/usr/bin/env python3
"""Custom Nemotron 3.5 Lightning EP4 LoRA SFT A/B sweep for 4x H200.

Runs only on the provided HF Jobs H200x4 node. It unpacks two source archives
created from exact git commits, pins and materializes the dataset, checks that
all four GPUs are in one NVLink domain, runs a 5-step A/B smoke test, searches
the base's largest fitting batch at each sequence length, then runs three
paired 25-step measurements per side and point.

This is a custom EP4 benchmark, NOT the official EP8 reference row.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

BASE_COMMIT = "f46dfdbb0bd1217101ed308fd449485d0602d01e"
HEAD_COMMIT = "a895a27eb198cc912acd731ee2fa70556aaa923d"
MODEL_ID = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
MODEL_REVISION = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"
DATASET_ID = "HuggingFaceH4/ultrachat_200k"
DATASET_REVISION = "8049631c405ae6576f93f445c6b8166f76f5505a"
DATASET_ROWS = 4096
SEQUENCES = [1024, 2048, 4096, 8192, 16384, 32768]
MAX_BATCH_TOKENS = 49152
MAX_BATCH_PROBES = 6
REPEATS = 3
STEPS = 25
SMOKE_STEPS = 5
LAUNCH_TIMEOUT_SECONDS = 1800

WORK = Path("/workspace")
REPO = WORK / "halo"
BASE_TREE = REPO
HEAD_TREE = WORK / "halo-head"
DATA_DIR = WORK / "ultrachat_4096"
CONFIG_DIR = WORK / "configs"
RESULTS_DIR = WORK / "ep4-results"

OOM_RE = re.compile(
    r"out of memory|OutOfMemoryError|CUDA error: memory allocation|CUBLAS_STATUS_ALLOC_FAILED",
    re.IGNORECASE,
)
# Transformers/Halo print metric dictionaries with string-valued numbers, e.g.
# {'avg_tokens_per_second': '6545'}. Earlier parsing accepted only bare JSON
# numbers and therefore rejected an otherwise successful training process.
_NUMBER = r"([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)"
_QUOTED_NUMBER = r"['\"]?" + _NUMBER + r"['\"]?"
TPS_RE = re.compile(r"['\"]avg_tokens_per_second['\"]\s*:\s*" + _QUOTED_NUMBER)
STEP_RE = re.compile(r"['\"]avg_step_time_seconds['\"]\s*:\s*" + _QUOTED_NUMBER)
PEAK_RE = re.compile(r"['\"]training_peak_allocated_gb['\"]\s*:\s*" + _QUOTED_NUMBER)


def run(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None,
        check: bool = True, capture: bool = False, timeout: int | None = None) -> subprocess.CompletedProcess:
    print("\n$ " + " ".join(str(x) for x in cmd), flush=True)
    result = subprocess.run(
        cmd, cwd=str(cwd) if cwd else None, env=env,
        text=True, stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None, timeout=timeout,
    )
    if capture and result.stdout:
        print(result.stdout[-12000:], flush=True)
    if check and result.returncode != 0:
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(cmd)}")
    return result


def check_hardware() -> None:
    print("\n=== GPU inventory ===", flush=True)
    run(["nvidia-smi"])
    topo = run(["nvidia-smi", "topo", "-m"], capture=True).stdout or ""
    print("\n=== GPU topology ===\n" + topo, flush=True)
    names = run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture=True).stdout or ""
    gpu_names = [x.strip() for x in names.splitlines() if x.strip()]
    if len(gpu_names) != 4 or any("H200" not in name for name in gpu_names):
        raise RuntimeError(f"Expected exactly four H200 GPUs, got {gpu_names}")

    # Halo EP4 must fit a single NVLink domain. Require an NVLink-class path for
    # every GPU pair instead of silently falling back to PCIe.
    gpu_rows: dict[int, list[str]] = {}
    for line in topo.splitlines():
        parts = line.split()
        if parts and re.fullmatch(r"GPU\d+", parts[0]):
            idx = int(parts[0][3:])
            gpu_rows[idx] = parts[1:5]
    if len(gpu_rows) == 4:
        bad = []
        for i in range(4):
            cells = gpu_rows.get(i, [])
            for j in range(4):
                if i == j:
                    continue
                path = cells[j] if j < len(cells) else "?"
                if not path.startswith("NV"):
                    bad.append(f"GPU{i}->GPU{j}={path}")
        if bad:
            raise RuntimeError(
                "The four H200s do not appear to form one fully NVLink-connected domain: "
                + ", ".join(bad)
                + ". Stop here; EP4/DeepEP needs the supported NVLink topology."
            )
    else:
        raise RuntimeError("Could not parse nvidia-smi topo -m; inspect the printed topology before training.")

    import torch
    print(f"PyTorch {torch.__version__}; CUDA build {torch.version.cuda}; CUDA available={torch.cuda.is_available()}", flush=True)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 4:
        raise RuntimeError(f"Expected 4 visible CUDA devices, found {torch.cuda.device_count()}")
    for i in range(4):
        for j in range(4):
            if i != j and not torch.cuda.can_device_access_peer(i, j):
                raise RuntimeError(f"CUDA P2P is unavailable between GPU{i} and GPU{j}")
    print("Hardware preflight passed: four H200s, NVLink paths and CUDA P2P confirmed.", flush=True)


def unpack_source_archives(base_tar: Path, head_tar: Path) -> tuple[Path, Path]:
    if not base_tar.is_file() or not head_tar.is_file():
        raise FileNotFoundError(f"Missing source archives: base={base_tar}, candidate={head_tar}")
    if BASE_TREE.exists():
        shutil.rmtree(BASE_TREE)
    if HEAD_TREE.exists():
        shutil.rmtree(HEAD_TREE)
    BASE_TREE.mkdir(parents=True, exist_ok=True)
    HEAD_TREE.mkdir(parents=True, exist_ok=True)
    run(["tar", "-xf", str(base_tar), "-C", str(WORK)])
    run(["tar", "-xf", str(head_tar), "-C", str(WORK)])
    required = ["scripts/training/sft.py", "examples/sft/nemotron_h/nemotron-3.5-lightning-ep8-lora.yaml"]
    for tree_name, tree in (("base", BASE_TREE), ("candidate", HEAD_TREE)):
        missing = [p for p in required if not (tree / p).is_file()]
        if missing:
            raise RuntimeError(f"{tree_name} archive is missing required files: {missing}")
    manifest_path = Path("/input/commits.json")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("base_commit") != BASE_COMMIT or manifest.get("candidate_commit") != HEAD_COMMIT:
        raise RuntimeError(f"Commit manifest mismatch: {manifest}")
    print(f"Verified source archive labels: base={BASE_COMMIT}; candidate={HEAD_COMMIT}", flush=True)
    return BASE_TREE, HEAD_TREE


def prepare_dataset() -> dict[str, Any]:
    from datasets import load_dataset

    if DATA_DIR.exists():
        shutil.rmtree(DATA_DIR)
    print(
        f"\nDownloading pinned {DATASET_ID}@{DATASET_REVISION}, split=train_sft; "
        f"selecting the first {DATASET_ROWS} rows.", flush=True
    )
    ds = load_dataset(DATASET_ID, split="train_sft", revision=DATASET_REVISION)
    if len(ds) < DATASET_ROWS:
        raise RuntimeError(f"Dataset unexpectedly has only {len(ds)} training rows")
    ds = ds.select(range(DATASET_ROWS))
    if "messages" not in ds.column_names:
        raise RuntimeError(f"Expected a 'messages' column, got {ds.column_names}")
    DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(DATA_DIR))
    manifest = {
        "dataset": DATASET_ID,
        "revision": DATASET_REVISION,
        "split": "train_sft",
        "selected_rows": DATASET_ROWS,
        "selection": "first 4096 rows in pinned split order",
        "fingerprint": getattr(ds, "_fingerprint", None),
        "columns": ds.column_names,
        "rows": len(ds),
        "halo_test_split": "test_size=0.01, seed=42 inside Halo loader",
    }
    (WORK / "dataset-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)
    return manifest


def config_for(tree: Path, seq: int, batch: int, output_dir: Path, steps: int) -> Path:
    import yaml

    recipe_path = tree / "examples/sft/nemotron_h/nemotron-3.5-lightning-ep8-lora.yaml"
    with recipe_path.open() as f:
        cfg = yaml.safe_load(f)

    # Start with Halo's shipped LoRA recipe, preserving the exact model/adapters,
    # then make the custom EP4 measurement protocol explicit.
    cfg.update({
        "model_revision": MODEL_REVISION,
        "dataset": str(DATA_DIR),
        "conversation_field": "messages",
        "test_size": 0.01,
        "train_on_completions_only": True,
        "expert_parallel_size": 4,
        "fp32_grad_reduce": True,
        "use_grouped_gemm": True,
        "ep_lazy_loading": True,
        "save_sharded_ep": False,
        "max_length": int(seq),
        "per_device_train_batch_size": int(batch),
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 1,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": True},
        "max_steps": int(steps),
        "train_sampling_strategy": "sequential",
        "average_tokens_across_devices": True,
        "optim": "adamw_torch_fused",
        "lr_scheduler_type": "constant",
        "warmup_steps": 0,
        "weight_decay": 0.0,
        "max_grad_norm": 1.0,
        "seed": 42,
        "data_seed": 42,
        "save_strategy": "no",
        "eval_strategy": "no",
        "output_dir": str(output_dir),
        "logging_steps": 1,
        "logging_first_step": True,
        "report_to": "none",
        "dataloader_num_workers": 2,
        "enable_efficiency_metrics": True,
        "overwrite_output_dir": True,
    })
    # The recipe's epoch budget is superseded by max_steps; remove it to avoid ambiguity.
    cfg.pop("num_train_epochs", None)
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    path = CONFIG_DIR / f"ep4-lora-s{seq}-b{batch}-{steps}.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    return path


def run_launch(tree_name: str, tree: Path, seq: int, batch: int, repeat: str,
               steps: int, *, probe: bool = False) -> dict[str, Any]:
    stamp = f"{tree_name}-s{seq}-b{batch}-{repeat}"
    out_dir = RESULTS_DIR / "training" / tree_name / f"s{seq}" / f"b{batch}" / str(repeat)
    log_path = RESULTS_DIR / "logs" / f"{stamp}.log"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    config = config_for(tree, seq, batch, out_dir, steps)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(tree) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["WANDB_DISABLED"] = "true"
    cmd = [
        "torchrun", "--standalone", "--nnodes=1", "--nproc_per_node=4",
        "scripts/training/sft.py", str(config),
    ]
    print(
        f"\n[{ 'PROBE' if probe else 'MEASURE' }] {tree_name} seq={seq} batch={batch} "
        f"repeat={repeat}; log={log_path}", flush=True
    )
    try:
        result = subprocess.run(
            cmd, cwd=str(tree), env=env, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            timeout=LAUNCH_TIMEOUT_SECONDS,
        )
        log = result.stdout or ""
        log_path.write_text(log)
    except subprocess.TimeoutExpired as exc:
        log = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        log_path.write_text(log + "\nLAUNCH TIMEOUT\n")
        if probe:
            print(f"Probe timed out at seq={seq}, batch={batch}; treating as not fitting.", flush=True)
            return {"status": "timeout", "tree": tree_name, "seq": seq, "batch": batch, "repeat": repeat,
                    "log": str(log_path)}
        raise RuntimeError(f"Measured run timed out: {log_path}") from exc

    # Show the tail so the HF Job log remains readable while complete logs are saved.
    print("\n".join(log.splitlines()[-30:]), flush=True)
    if result.returncode != 0:
        if OOM_RE.search(log):
            print(f"OOM at seq={seq}, batch={batch} on {tree_name}.", flush=True)
            return {"status": "oom", "tree": tree_name, "seq": seq, "batch": batch, "repeat": repeat,
                    "log": str(log_path)}
        raise RuntimeError(
            f"Training failed (exit {result.returncode}) for {stamp}. Inspect {log_path}.\n"
            + "\n".join(log.splitlines()[-80:])
        )

    tps = [float(x) for x in TPS_RE.findall(log)]
    step_times = [float(x) for x in STEP_RE.findall(log)]
    peaks = [float(x) for x in PEAK_RE.findall(log)]
    if not tps:
        raise RuntimeError(f"No avg_tokens_per_second metric found in {log_path}; check EfficiencyCallback logs.")
    record = {
        "status": "ok", "tree": tree_name, "seq": seq, "batch": batch, "repeat": repeat,
        "steps": steps, "avg_tokens_per_second": tps[-1],
        "avg_step_time_seconds": step_times[-1] if step_times else None,
        "training_peak_allocated_gb": peaks[-1] if peaks else None,
        "log": str(log_path), "config": str(config),
    }
    append_jsonl(RESULTS_DIR / "runs.jsonl", record)
    print("RESULT " + json.dumps(record, sort_keys=True), flush=True)
    return record


def append_jsonl(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(value, sort_keys=True) + "\n")


def search_max_batch(seq: int) -> int:
    limit = max(1, MAX_BATCH_TOKENS // seq)
    probes = 0

    def fits(batch: int) -> bool:
        nonlocal probes
        probes += 1
        if batch > limit:
            return False
        result = run_launch("base", BASE_TREE, seq, batch, f"max-probe-{probes}", STEPS, probe=True)
        return result["status"] == "ok"

    # Same doubling + bisection strategy as Halo's reference runner:
    # six probes, starting at batch 1, with the official 49,152 token cap.
    if not fits(1):
        print(f"Base does not fit batch 1 at seq={seq}; no max-batch point.", flush=True)
        return 0
    low = 1
    high = limit + 1
    while low * 2 < high and probes < MAX_BATCH_PROBES:
        candidate = low * 2
        if fits(candidate):
            low = candidate
        else:
            high = candidate
    while high - low > 1 and probes < MAX_BATCH_PROBES:
        middle = (low + high) // 2
        if fits(middle):
            low = middle
        else:
            high = middle
    print(f"MAX_BATCH seq={seq}: {low} (limit={limit}, probes={probes})", flush=True)
    return low


def median(values: list[float]) -> float:
    return statistics.median(values)


def read_successful_smoke_log(tree_name: str) -> dict[str, Any] | None:
    """Recover a completed smoke run saved by an earlier job attempt."""
    log_path = RESULTS_DIR / "logs" / f"{tree_name}-s8192-b1-smoke.log"
    if not log_path.is_file():
        return None
    log = log_path.read_text(errors="replace")
    tps = [float(x) for x in TPS_RE.findall(log)]
    if not tps:
        return None
    step_times = [float(x) for x in STEP_RE.findall(log)]
    peaks = [float(x) for x in PEAK_RE.findall(log)]
    record = {
        "status": "ok", "tree": tree_name, "seq": 8192, "batch": 1,
        "repeat": "smoke", "steps": SMOKE_STEPS,
        "avg_tokens_per_second": tps[-1],
        "avg_step_time_seconds": step_times[-1] if step_times else None,
        "training_peak_allocated_gb": peaks[-1] if peaks else None,
        "log": str(log_path), "recovered_from_previous_job": True,
    }
    append_jsonl(RESULTS_DIR / "runs.jsonl", record)
    print("RECOVERED_SMOKE " + json.dumps(record, sort_keys=True), flush=True)
    return record


def run_smoke() -> None:
    print("\n=== 5-step smoke test: base and candidate, EP4 LoRA, 8k x batch 1 ===", flush=True)
    # The first attempt completed the base smoke run, then failed while parsing
    # its quoted metric values. It never started the candidate smoke run. Reuse
    # the successful base log and run only the missing candidate smoke test.
    a = read_successful_smoke_log("base") or run_launch("base", BASE_TREE, 8192, 1, "smoke", SMOKE_STEPS)
    b = read_successful_smoke_log("head") or run_launch("head", HEAD_TREE, 8192, 1, "smoke", SMOKE_STEPS)
    if a["status"] != "ok" or b["status"] != "ok":
        raise RuntimeError(f"Smoke test did not complete: base={a}, candidate={b}")
    ratio = b["avg_tokens_per_second"] / a["avg_tokens_per_second"]
    print(
        f"Smoke test passed: base={a['avg_tokens_per_second']:.2f}, "
        f"candidate={b['avg_tokens_per_second']:.2f}, speedup={ratio:.4f}x. Starting full sweep.",
        flush=True,
    )


def restore_previous_results() -> None:
    """Restore the previous attempt's logs from the persistent output volume, if present."""
    previous = Path("/output/ep4_h200_sweep_results.tar.gz")
    if not previous.is_file():
        return
    print(f"\nFound previous results archive {previous}; restoring saved logs.", flush=True)
    with tarfile.open(previous, "r:gz") as archive:
        members = archive.getmembers()
        for member in members:
            target = (WORK / member.name).resolve()
            if WORK.resolve() not in target.parents and target != WORK.resolve():
                raise RuntimeError(f"Unsafe path in previous result archive: {member.name}")
        archive.extractall(WORK)
    print("Previous results restored. Completed smoke runs can be reused.", flush=True)


def paired_measure(tree_index: int, seq: int, batch: int, point_label: str) -> dict[str, Any]:
    base_values: list[float] = []
    head_values: list[float] = []
    base_runs, head_runs = [], []
    for repeat in range(1, REPEATS + 1):
        order = [("base", BASE_TREE), ("head", HEAD_TREE)]
        if (tree_index + repeat) % 2:
            order.reverse()
        for name, tree in order:
            result = run_launch(name, tree, seq, batch, f"{point_label}-r{repeat}", STEPS)
            if result["status"] != "ok":
                raise RuntimeError(f"Expected a measured point to fit, got {result}")
            if name == "base":
                base_values.append(result["avg_tokens_per_second"])
                base_runs.append(result)
            else:
                head_values.append(result["avg_tokens_per_second"])
                head_runs.append(result)
    b, h = median(base_values), median(head_values)
    summary = {
        "point": point_label, "seq": seq, "batch": batch,
        "repeats_per_side": REPEATS,
        "baseline_median_tokens_per_second_per_gpu": b,
        "candidate_median_tokens_per_second_per_gpu": h,
        "speedup": h / b,
        "gain_percent": (h / b - 1.0) * 100.0,
        "baseline_runs": base_runs,
        "candidate_runs": head_runs,
    }
    append_jsonl(RESULTS_DIR / "points.jsonl", summary)
    print("POINT " + json.dumps(summary, sort_keys=True), flush=True)
    return summary


def write_summary(points: list[dict[str, Any]], dataset_manifest: dict[str, Any], topology: str) -> None:
    speedups = [p["speedup"] for p in points]
    geometric_mean = 1.0
    if speedups:
        geometric_mean = __import__("math").prod(speedups) ** (1 / len(speedups))
    present = {(p["seq"], p["point"]) for p in points}
    missing_points = [
        {"seq": seq, "point": point}
        for seq in SEQUENCES
        for point in ("batch1", "batchmax")
        if (seq, point) not in present
    ]
    final = {
        "benchmark_type": "custom EP4 Nemotron Lightning LoRA SFT; not the official EP8 reference row",
        "base_commit": BASE_COMMIT,
        "candidate_commit": HEAD_COMMIT,
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "hardware": "4x NVIDIA H200",
        "expert_parallel_size": 4,
        "sequence_lengths": SEQUENCES,
        "max_batch_token_cap": MAX_BATCH_TOKENS,
        "max_batch_probe_budget": MAX_BATCH_PROBES,
        "repeats_per_side": REPEATS,
        "steps_per_launch": STEPS,
        "warmup": "2 internal EfficiencyCallback steps; plus separate 5-step base/head smoke test not included in measurements",
        "metric": "avg_tokens_per_second, Halo EfficiencyCallback; unique tokens/s/GPU",
        "geometric_mean_speedup": geometric_mean,
        "expected_point_rows": 12,
        "completed_point_rows": len(points),
        "points_complete": len(points) == 12 and not missing_points,
        "missing_points": missing_points,
        "points": points,
        "dataset": dataset_manifest,
        "topology": topology,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "summary.json").write_text(json.dumps(final, indent=2) + "\n")
    with (RESULTS_DIR / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "point", "seq", "batch", "repeats_per_side",
            "baseline_median_tokens_per_second_per_gpu", "candidate_median_tokens_per_second_per_gpu",
            "speedup", "gain_percent",
        ])
        writer.writeheader()
        for p in points:
            writer.writerow({k: p[k] for k in writer.fieldnames})
    print("\n=== FINAL SWEEP SUMMARY ===\n" + json.dumps(final, indent=2), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-tar", type=Path, default=Path("/input/base.tar"))
    parser.add_argument("--head-tar", type=Path, default=Path("/input/candidate.tar"))
    args = parser.parse_args()
    restore_previous_results()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    topology_result = run(["nvidia-smi", "topo", "-m"], capture=True)
    topology = topology_result.stdout or ""
    try:
        check_hardware()
        unpack_source_archives(args.base_tar, args.head_tar)
        dataset_manifest = prepare_dataset()
        run_smoke()
        points: list[dict[str, Any]] = []
        point_index = 0
        for seq in SEQUENCES:
            print(f"\n================ SEQUENCE {seq} ================", flush=True)
            max_batch = search_max_batch(seq)
            if max_batch == 0:
                print(f"Skipping seq={seq}: even batch 1 does not fit on the base.", flush=True)
                continue
            points.append(paired_measure(point_index, seq, 1, "batch1"))
            point_index += 1
            if max_batch > 1:
                points.append(paired_measure(point_index, seq, max_batch, "batchmax"))
                point_index += 1
            else:
                # batch=max resolves to batch=1, so reuse the exact same measured
                # point rather than paying for a duplicate 6-launch measurement.
                alias = dict(points[-1])
                alias["point"] = "batchmax"
                alias["reused_measurement_from"] = "batch1"
                points.append(alias)
                print(f"seq={seq}: maximum batch is 1; batch=max aliases the batch-1 measurement.", flush=True)
        if not points:
            raise RuntimeError("No complete benchmark points were measured.")
        write_summary(points, dataset_manifest, topology)
        return 0
    finally:
        # Always publish whatever logs/results exist, even if a later launch fails.
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        output_tar = Path("/output/ep4_h200_sweep_results.tar.gz")
        output_tar.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(output_tar, "w:gz") as tar:
            if RESULTS_DIR.exists():
                tar.add(RESULTS_DIR, arcname="ep4-results")
            manifest = WORK / "dataset-manifest.json"
            if manifest.exists():
                tar.add(manifest, arcname="dataset-manifest.json")
        print(f"Saved results archive: {output_tar}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())

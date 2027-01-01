#!/usr/bin/env python3
"""Benchmark isolated MLX projections with the Release Xcode test bundle.

From a checkout with submodules initialized on an idle Apple silicon Mac:
  python3 tools/bench-projections.py --smoke --output /tmp/smoke.jsonl
  python3 tools/bench-projections.py --output /tmp/projections.jsonl

Fresh synchronous FP16 calls include graph creation, submission and completion.
Weights are reused and may be cache-hot. Rows count tokens; gather routes eight
of sixteen experts per token. latencyUS is the median, p95US is nearest-rank.
relativeRMSError checks kernel math against unpacked weights; sourceRelativeRMSError
includes quantization loss against the original FP16 weights. Neither estimates
task quality. Use a Metal trace for actual kernel names or GPU-only durations.
"""

import argparse
import json
import math
import os
import plistlib
import statistics
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = "MLXTests"
SUITE = "ProjectionDispatchBenchmarks"


def configure(spec, results, smoke):
    """Patch only the disposable xctestrun, supporting both Xcode formats."""
    if "TestConfigurations" in spec:
        targets = [t for c in spec["TestConfigurations"] if c.get("IsEnabled", True)
                   for t in c["TestTargets"] if t.get("BlueprintName") == TARGET]
    else:
        targets = [spec[TARGET]] if TARGET in spec else []
    if len(targets) != 1:
        raise ValueError(f"Expected one enabled {TARGET} target, found {len(targets)}")
    targets[0].setdefault("EnvironmentVariables", {}).update(
        MLX_PROJECTION_RESULTS=str(results),
        MLX_PROJECTION_SMOKE="1" if smoke else "0",
    )


def summarize(samples, smoke, metadata):
    projections = ["dense", "gateUp"] if smoke else ["dense", "wide", "gateUp", "down"]
    rows = [1, 4] if smoke else [1, 2, 3, 4, 6, 8, 16, 32]
    expected = {(p, m, f) for p in projections for m in rows for f in ("affine", "mxfp4")}
    records = []
    for sample in samples:
        key = sample["projection"], sample["rows"], sample["mode"]
        if key not in expected:
            raise ValueError(f"Duplicate or unexpected projection {key}")
        expected.remove(key)
        times = sorted(sample["elapsedNS"])
        if len(times) != (3 if smoke else 21) or times[0] <= 0:
            raise ValueError(f"Invalid timings for {key}")
        records.append(dict(
            sample, **metadata,
            latencyUS=statistics.median(times) / 1000,
            p95US=times[math.ceil(len(times) * 0.95) - 1] / 1000,
        ))
    if expected:
        raise ValueError(f"Missing projections {sorted(expected)}")
    return records


def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true", help="Check plumbing only (8 records).")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused output file")
    if not args.output.parent.is_dir():
        parser.error("Output directory does not exist")

    metadata = dict(
        revision=command("git", "rev-parse", "HEAD"),
        nativeRevision=command("git", "-C", "Source/Cmlx/mlx", "rev-parse", "HEAD"),
        dirty=bool(command("git", "status", "--porcelain")),
        chip=command("sysctl", "-n", "machdep.cpu.brand_string"),
        osVersion=command("sw_vers", "-productVersion"),
        xcode=command("xcodebuild", "-version"),
        smoke=args.smoke, dtype="float16", warmups=4,
    )
    # Avoid host-side injection of stale benchmark controls through xcodebuild.
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("MLX_", "TEST_RUNNER_MLX_"))}
    destination = ["-destination", "platform=macOS,arch=arm64"]
    selection = [f"-only-testing:{TARGET}/{SUITE}", "-parallel-testing-enabled", "NO"]
    with tempfile.TemporaryDirectory(prefix="mlx-projections-") as tmp:
        work = Path(tmp)
        subprocess.run([
            "xcodebuild", "build-for-testing", "-scheme", "mlx-swift-Package",
            "-configuration", "Release", "-derivedDataPath", tmp, *destination, *selection,
            # Release tests use @testable imports. Only these unrelated fixtures need DEBUG.
            "ENABLE_TESTABILITY=YES",
            "EXCLUDED_SOURCE_FILE_NAMES=WiredMemoryLifecycleTests.swift WiredMemoryTests.swift",
        ], cwd=ROOT, env=env, check=True)
        runs = list((work / "Build/Products").glob("*.xctestrun"))
        if len(runs) != 1:
            raise RuntimeError(f"Expected exactly one test run, found {runs}")
        results = work / "samples.json"
        spec = plistlib.loads(runs[0].read_bytes())
        configure(spec, results, args.smoke)
        runs[0].write_bytes(plistlib.dumps(spec))
        subprocess.run([
            "xcodebuild", "test-without-building", "-xctestrun", str(runs[0]),
            *destination, *selection,
        ], cwd=ROOT, env=env, check=True)
        if not results.is_file():
            raise RuntimeError("No benchmark results; check the test selector and environment")
        records = summarize(json.loads(results.read_text()), args.smoke, metadata)
    with args.output.open("x", encoding="utf-8") as output:
        for record in records:
            print(json.dumps(record, allow_nan=False, sort_keys=True), file=output)
    print(f"Wrote {len(records)} records to {args.output}")


if __name__ == "__main__":
    main()

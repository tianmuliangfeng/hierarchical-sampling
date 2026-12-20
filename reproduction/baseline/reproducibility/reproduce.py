"""Recompute and verify the paper's statistics and exact examples offline."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent
THEORY = ROOT / "theory"
ANALYSIS = ROOT / "analysis"
RESULTS = ROOT / "results"
# Each generated JSON uses the same filename as its frozen reference.
REPLAYS = {
    "analysis": (ANALYSIS / "compare_decoders.py", ["analysis_cpu.json", "analysis_gpu.json"]),
    "pass-at-m": (ANALYSIS / "pass_at_m_audit.py", ["pass_at_m_audit.json"]),
    "threshold": (ANALYSIS / "threshold_audit.py", ["threshold_audit.json"]),
    "head-bound": (THEORY / "verify_head_bound.py", ["head_bound_verification.json"]),
    "huffman": (THEORY / "verify_huffman.py", ["huffman_verification.json"]),
    "theorem": (THEORY / "verify_theorems.py", ["theorem_verification.json"]),
    "v9-examples": (THEORY / "verify_boundary_examples.py", []),
}


def run(selected, out):
    if out.resolve().is_relative_to(RESULTS):
        raise ValueError("Choose a replay output directory separate from the frozen reference files.")
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env.pop("PYTHONOPTIMIZE", None)  # The original verification code uses assertions.
    for name in selected:
        script, files = REPLAYS[name]
        args = [sys.executable, "-B", "-X", "utf8", str(script)]
        if name == "analysis":
            args.extend(["--out-dir", str(out)])
        elif files:
            args.extend(["--output", str(out / files[0])])
        print(f"Running {name} ...", flush=True)
        result = subprocess.run(args, cwd=ROOT, env=env, capture_output=True)
        if result.returncode:
            sys.stderr.buffer.write(result.stdout + result.stderr)
            raise SystemExit(result.returncode)
        for filename in files:
            actual = json.loads((out / filename).read_text(encoding="utf8"))
            expected = json.loads((RESULTS / filename).read_text(encoding="utf8"))
            if actual != expected:
                raise ValueError(f"{name}: recomputed {filename} differs from the frozen reference")
            print(f"  {filename} matches the frozen JSON.")
        if not files:
            print(result.stdout.decode("utf8").strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=REPLAYS, default=list(REPLAYS),
                        help="Selected analyses (default: all).")
    parser.add_argument("--out-dir", type=Path,
                        help="Keep recomputed outputs here; otherwise use a temporary directory.")
    args = parser.parse_args()
    if args.out_dir is not None:
        run(args.only, args.out_dir.resolve())
    else:
        with tempfile.TemporaryDirectory(prefix="hierarchical-top-p-") as folder:
            run(args.only, Path(folder))


if __name__ == "__main__":
    main()

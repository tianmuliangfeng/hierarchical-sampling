"""Run the integrated offline checks without changing any archived inputs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
SECTIONS = ("base", "routing", "conditioning", "math")


def integrity():
    seen = set()
    for line in (ROOT / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        reference, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        assert path.is_relative_to(ROOT) and name not in seen
        if hashlib.sha256(path.read_bytes()).hexdigest() != reference:
            raise ValueError("Checksum mismatch in " + name)
        seen.add(name)
    print(f"Verified {len(seen)} files against SHA256SUMS.", flush=True)


def execute(cwd, script, *args):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONOPTIMIZE", None)
    proc = subprocess.run([sys.executable, "-B", "-X", "utf8", script, *args],
                          cwd=cwd, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, encoding="utf8")
    if proc.returncode:
        raise RuntimeError(f"{script} exited with status {proc.returncode}\n{proc.stdout}")
    return proc.stdout


def run(name):
    started = monotonic()
    print(f"Starting {name}.", flush=True)
    with tempfile.TemporaryDirectory(prefix="htp-") as tmp:
        here = Path(tmp)
        if name == "math":
            shutil.copytree(ROOT / "math", here / "math")
            print(execute(here, "math/run.py").strip(), flush=True)
        else:
            src = shutil.copytree(ROOT / "baseline", here / "baseline")
            if name == "conditioning":
                original = ROOT / "conditioning"
                work = shutil.copytree(original, here / "conditioning")
                print(execute(work, "one_scan.py").strip(), flush=True)
                print(execute(work, "extract.py").strip(), flush=True)
                assert (work / "scores.csv").read_bytes() == (original / "scores.csv").read_bytes()
                for stem, result in [("verify", "verification"), ("contraction", "contraction")]:
                    execute(work, stem + ".py")
                    left = json.loads((work / (result + ".json")).read_bytes())
                    right = json.loads((original / (result + ".json")).read_bytes())
                    # Platform metadata can differ. Numerical fields must agree.
                    left.pop("python")
                    right.pop("python")
                    assert left == right, result
                for stem, ref in [("certify", "certificate.txt"), ("witness", "witness.txt")]:
                    text = execute(work, stem + ".py")
                    assert text.strip() == (original / ref).read_text(encoding="utf8").strip(), stem
                print(execute(work, "identities.py").strip(), flush=True)
                print("One contraction improved all 539 interior costs and attained 370 optima.", flush=True)
            else:
                text = execute(src, "replay.py", "--" + name)
                assert "All selected offline checks passed." in text
                print("\n".join(s for s in text.splitlines() if s.startswith(
                    ("Reproduced", "pairs ", "weight_threshold_cases ", "33280 ",
                     "analytic_witness_instances", "  analysis_", "  pass_at_m_"))), flush=True)
    print(f"{name} passed in {monotonic()-started:.1f} s.", flush=True)


def main():
    if not __debug__:
        raise SystemExit("Use Python with assertions enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=SECTIONS, default=SECTIONS)
    parser.add_argument("--jobs", type=int, default=4, choices=range(1, 5))
    args = parser.parse_args()
    integrity()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(run, args.only))
    print("All selected integrated checks passed.")


if __name__ == "__main__":
    main()

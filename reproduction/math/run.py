"""Replay all finite theory checks against results.json. Python 3.10+, no packages."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import contraction
import examples
import hardness
import onecut
import search
import ternary


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Replace the reference after all checks pass.")
    args = parser.parse_args()
    dest = Path(__file__).with_name("results.json")
    report = {}
    for mod in (hardness, onecut, ternary, contraction, search, examples):
        started = perf_counter()
        report[mod.__name__] = mod.run()
        print("%s passed in %.2f s" % (mod.__name__, perf_counter()-started), flush=True)
    data = json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if args.write:
        dest.write_text(data, encoding="ascii", newline="\n")
    else:
        observed = json.loads(data)
        reference = json.loads(dest.read_text(encoding="ascii"))
        assert observed.keys() == reference.keys()
        for name in observed:
            assert observed[name] == reference[name], "Reference mismatch in " + name
        print("All finite checks matched the reference.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Pair the two small FO2 evaluation files, optionally with a Combined control journal."""
import argparse
import gzip
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hulhe_escher import range_v2_fo2 as match


def compare(general, specialist, combined=None):
    rows = None
    if combined:
        with gzip.open(combined, "rt") as f:
            archive = json.load(f)
        meta = archive["binding"]
        if (meta["protocol"] != match.engineering.MATCH or meta["seed"] != match.REPLICATION_SEED
                or meta["identity"] != match.engineering.identity()
                or meta["references"]["assessment.json"] != match.ASSESSMENT_SHA256):
            raise ValueError("Combined control uses different settings")
        rows = archive["rows"]
    result = match.compare_files(json.loads(general.read_text()), json.loads(specialist.read_text()), rows)
    if combined:
        result.update(control_run=archive["run_name"], control_threads=meta["threads"],
                      different_thread_budget=meta["threads"] != match.MATCH_THREADS)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--general", type=Path, required=True)
    p.add_argument("--specialist", type=Path, required=True)
    p.add_argument("--combined", type=Path, help="Optional Combined progress.json.gz")
    p.add_argument("--output", type=Path)
    options = vars(p.parse_args())
    output = options.pop("output")
    result = compare(**options)
    if output:
        output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

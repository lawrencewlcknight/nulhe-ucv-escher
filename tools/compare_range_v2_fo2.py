#!/usr/bin/env python3
"""Pair the two small FO2 evaluation files, optionally with a Combined control journal."""
import argparse
import gzip
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hulhe_escher import range_v2_fo2 as match
from hulhe_escher import combined_fo2_match as combined_match
from hulhe_escher.checkpointing import sha256_file

# Journal digests recorded in the two completed Combined Search jobs.
CONTROL_SHA256 = ("cbc8209ad1b2d91fc09f61170b57e9bcf2c94875dd77bc8fcce1c062cef72208",
                  "a4730bf2bd9be62d097776a9e2eeab2372ccb3c03c163dbe3e5b3f046e0f6ccb")


def compare(general, specialist, combined=None, combined_extension=None):
    agents = [json.loads(path.read_text()) for path in (general, specialist)]
    extended = agents[0]["binding"]["protocol"] == match.EXTENSION_PROTOCOL
    if bool(combined_extension) != bool(combined and extended):
        raise ValueError("For an extended comparison supply both Combined journals or neither")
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
        if extended:
            if (sha256_file(combined), sha256_file(combined_extension)) != CONTROL_SHA256:
                raise ValueError("Expected the two archived Combined Search journals in order")
            with gzip.open(combined_extension, "rt") as f:
                extra = json.load(f)
            if (archive["run_name"] != combined_match.PRIOR_RUN or extra["run_name"] != combined_match.EXTENSION_RUN
                    or extra["binding"]["protocol"] != combined_match.EXTENSION_PROTOCOL
                    or any(extra["binding"][k] != meta[k] for k in ("seed", "identity", "threads", "search"))
                    or meta["threads"] != match.MATCH_THREADS):
                raise ValueError("Incompatible Combined Search extension")
            rows = rows + extra["rows"]
    result = match.compare_files(*agents, rows)
    if combined:
        result.update(control_run=archive["run_name"], control_threads=meta["threads"],
                      different_thread_budget=meta["threads"] != match.MATCH_THREADS)
        if extended:
            result["control_extension_run"] = extra["run_name"]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--general", type=Path, required=True)
    p.add_argument("--specialist", type=Path, required=True)
    p.add_argument("--combined", type=Path, help="Optional Combined progress.json.gz")
    p.add_argument("--combined-extension", type=Path, help="Matching Combined +8k progress.json.gz")
    p.add_argument("--output", type=Path)
    options = vars(p.parse_args())
    output = options.pop("output")
    result = compare(**options)
    if output:
        output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

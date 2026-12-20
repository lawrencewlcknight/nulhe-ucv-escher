#!/usr/bin/env python3
"""Download verified round-robin summaries, never checkpoints, journals or logs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hulhe_escher import checkpoint_round_robin_cloud as cloud

MAX_REPORT_BYTES = 20 * 1024 * 1024


def selected_artifacts(receipt):
    if (receipt.get("experiment") != cloud.EXPERIMENT or
            receipt.get("final_publication_complete") is not True or
            not isinstance(receipt.get("status"), str) or
            not isinstance(receipt.get("artifacts"), list)):
        raise ValueError("Expected a final round-robin publication receipt")
    rows, seen = [], set()
    for row in receipt["artifacts"]:
        name = row.get("name")
        if not isinstance(name, str) or name in seen:
            raise ValueError("Invalid or duplicate receipt artifact")
        seen.add(name)
        if name not in cloud.DOWNLOAD_FILES or name == "completion.json":
            continue
        if (type(row.get("bytes")) is not int or not 0 <= row["bytes"] <= MAX_REPORT_BYTES
                or not re.fullmatch(r"[0-9a-f]{64}", str(row.get("sha256", "")))):
            raise ValueError("Invalid analytical artifact identity: " + name)
        rows.append(row)
    expected = set(cloud.DOWNLOAD_FILES) - {"completion.json"}
    if receipt["status"] == "COMPLETE" and {row["name"] for row in rows} != expected:
        raise ValueError("Completed round robin lacks required analytical reports")
    if "report.json" not in {row["name"] for row in rows}:
        raise ValueError("Publication receipt has no evaluation report")
    return rows


def download(run_name, output):
    uri = cloud.BUCKET + "/" + run_name
    cloud.validate_destination(uri)
    output = Path(output).absolute()
    if output.is_symlink():
        raise ValueError("Analysis output cannot be a symbolic link")
    output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix=".round-robin-analysis-", dir=output) as temporary:
        staged = Path(temporary)
        receipt_path = staged / "completion.json"
        subprocess.run(["gcloud", "storage", "cp", uri + "/completion.json", str(receipt_path)],
                       check=True, timeout=120)
        if receipt_path.stat().st_size > 1024 * 1024:
            raise ValueError("Oversized round-robin completion receipt")
        receipt = json.loads(receipt_path.read_text())
        rows = selected_artifacts(receipt)
        for row in rows:
            path = staged / row["name"]
            subprocess.run(["gcloud", "storage", "cp", uri + "/" + row["name"], str(path)],
                           check=True, timeout=120)
            if path.stat().st_size != row["bytes"] or cloud.digest(path) != row["sha256"]:
                raise ValueError("Analytical artifact checksum mismatch: " + row["name"])
        for name in [row["name"] for row in rows] + ["completion.json"]:
            shutil.move(str(staged / name), output / name)
    return dict(output=str(output.resolve()), status=receipt["status"], files=len(rows) + 1,
                raw_journal_downloaded=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--output", required=True, type=Path)
    print(json.dumps(download(**vars(parser.parse_args(argv))), indent=2))


if __name__ == "__main__":
    main()

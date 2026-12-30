"""Recover deterministic chunks and whole duplicate deals from a prior Batch job."""
import json
from pathlib import Path
import re
import time
from zipfile import ZIP_STORED, ZipFile

from .advanced_fo2_cloud import storage
from .advanced_fo2_protocol import DEFAULT_BUCKET
from .checkpointing import sha256_file
from .range_v2_workers import parallel
from .train import write_json


def local_name(name):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*\.(?:json|npy|npz)", name):
        raise ValueError("Unexpected recovery filename")
    return name


class Journal:
    """Upload immutable deltas before replacing the recovery index.

    The journal lives outside the scoring inputs. No mutable deployment file
    is visible to a scoring job until its preparation manifest is published.
    """
    def __init__(self, root, assets, checkpoint, uri, binding, progress):
        self.work = root/"work"
        self.work.mkdir()
        self.root, self.assets, self.checkpoint = root, assets, checkpoint
        self.uri, self.binding, self.progress = uri, binding, progress
        self.parts, self.pending = [], set()
        self.last_save = time.monotonic()

    def restore(self, old_uri, expected_digest):
        index = self.root/"previous.json"
        storage("cp", old_uri+"/recovery.json", index)
        if sha256_file(index) != expected_digest:
            raise ValueError("Recovery index changed after submission")
        data = json.loads(index.read_text())
        if data["uri"] != old_uri or data["binding"] != self.binding:
            raise ValueError("Recovery run has incompatible inputs or settings")
        for part in data["parts"]:
            origin, digest = part["uri"], part["sha256"]
            if (not re.fullmatch(re.escape(DEFAULT_BUCKET)+r"/hulhe-p320-range-[a-z0-9-]+", origin)
                    or not re.fullmatch("[0-9a-f]{64}", digest)):
                raise ValueError("Unexpected recovery source")
            path = self.root/"restore.zip"
            storage("cp", origin+"/recovery/"+digest+".zip", path)
            if sha256_file(path) != digest:
                raise ValueError("Recovery chunk checksum mismatch")
            with ZipFile(path) as archive:
                for key in archive.namelist():
                    (self.work/local_name(key)).write_bytes(archive.read(key))
            path.unlink()
            self.parts.append(part)

    def save(self, stage, completed, total):
        if not self.pending:
            return
        path = self.root/"changes.zip"
        with ZipFile(path, "w", compression=ZIP_STORED) as archive:
            for name in sorted(self.pending):
                archive.write(self.work/local_name(name), name)
        digest = sha256_file(path)
        storage("cp", path, self.uri+"/recovery/"+digest+".zip")
        part = dict(sha256=digest, uri=self.uri, stage=stage)
        index = self.root/"recovery.json"
        write_json(index, dict(uri=self.uri, binding=self.binding, parts=self.parts+[part]))
        storage("cp", index, self.uri+"/recovery.json")
        self.parts.append(part)
        self.pending.clear()
        path.unlink()
        self.last_save = time.monotonic()
        self.progress(stage, completed=completed, total=total)

    def once(self, name, function):
        path = self.work/local_name(name+".json")
        if path.exists():
            return json.loads(path.read_text())
        self.progress(name, completed=0, total=1)
        report, files = function()
        write_json(path, report)
        self.pending.update([path.name, *files])
        self.save(name, 1, 1)
        return json.loads(path.read_text())

    def batch(self, kind, count, *, phase=0, start=0):
        """Schedule missing units only. Return results in deterministic index order."""
        stage = f"{kind}-{phase}"
        paths = {i: self.work/f"{stage}-{i}.json" for i in range(start, start+count)}
        missing = [i for i, p in paths.items() if not p.exists()]
        completed = count-len(missing)
        if missing:
            self.progress(stage, completed=completed, total=count)
            try:
                for i, row, files in parallel(kind, phase, self.work, self.assets, self.checkpoint, missing):
                    path = paths[i]
                    if path.exists():
                        raise ValueError("Duplicate worker result")
                    write_json(path, row)
                    self.pending.update([path.name, *files])
                    completed += 1
                    if time.monotonic()-self.last_save >= 600 or len(self.pending) >= 1200:
                        self.save(stage, completed, count)
            finally:
                self.save(stage, completed, count)
        rows = []
        for i, path in paths.items():
            record = json.loads(path.read_text())
            if record.get("index", record.get("group_id")) != i:
                raise ValueError("Wrong task identifier in journal")
            rows.append(record)
        return rows

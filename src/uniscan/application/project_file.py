"""Portable UniScan snapshots. Only unpack into a fresh catalog directory."""

import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from uuid import uuid4
from zipfile import ZipFile, ZIP_STORED

from uniscan.io.atomic import replace_staged


MANIFEST = "autosave.json"
DRAFTS = "application_drafts.json"
LEGACY = "stage_drafts.json"
MAGIC = b"UniScan project 1"
MAX_METADATA = 64 * 1024 * 1024
ASSET = re.compile(
    r"pages/[a-f0-9]{32}/(?:(?:raw|original|current)\.png|(?:preview_raw|preview_original|preview_current|thumb)\.jpg)"
)


def _relocate(manifest, drafts, session):
    manifest["sessionDir"] = str(session)
    for section in ("pages", "splits", "history"):
        for key, record in drafts.get(section, {}).items():
            source = record.get("source")
            if isinstance(source, list) and len(source) == 3:
                # Keep the byte count and hash. Only the local prefix changes.
                source[0] = str(session / "pages" / key / "original.png")


def _assets(manifest):
    live = {item["entryId"] for item in manifest["entries"]}
    records = manifest["entries"] + manifest.get("quarantinedEntries", [])
    ids = {item["entryId"] for item in records}
    ids.update(parent["entryId"] for item in records for parent in item.get("spreadSources", []))
    if any(not re.fullmatch("[0-9a-f]{32}", key) for key in ids):
        raise ValueError("Invalid project page")
    required = {
        f"pages/{key}/{kind}.png" for key in live for kind in ("raw", "original", "current")
    }
    required.update(
        f"pages/{parent['entryId']}/raw.png"
        for item in manifest["entries"]
        for parent in item.get("spreadSources", [])
    )
    return ids, required


def save_snapshot(target: Path, directory: Path):
    if target.suffix.lower() != ".uniscan" or target.is_symlink():
        raise ValueError("Choose a .uniscan project file")
    if target.exists():
        with ZipFile(target) as old:
            if old.comment != MAGIC:
                raise ValueError("Cannot overwrite an unrelated file")
    manifest = json.loads((directory / MANIFEST).read_bytes())
    drafts = json.loads((directory / DRAFTS).read_bytes())
    session = Path(manifest["sessionDir"])
    ids, required = _assets(manifest)
    _relocate(manifest, drafts, Path("."))
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        staged = Path(temp) / "snapshot"
        with ZipFile(staged, "w") as archive:
            archive.comment = MAGIC
            if drafts.get("legacyRecovery"):
                archive.write(directory / LEGACY, LEGACY)
            for name, data in ((MANIFEST, manifest), (DRAFTS, drafts)):
                raw = json.dumps(data, ensure_ascii=False).encode()
                if len(raw) > MAX_METADATA:
                    raise ValueError("Project metadata too large")
                archive.writestr(name, raw)
            for key in sorted(ids):
                page = session / "pages" / key
                if not page.exists():
                    continue
                for path in page.iterdir():
                    name = path.relative_to(session).as_posix()
                    if ASSET.fullmatch(name) and path.resolve() == path and path.is_file():
                        archive.write(path, name)
                        required.discard(name)
            if required:
                raise ValueError("Missing project image")
        with staged.open("rb+") as stream:
            os.fsync(stream.fileno())
        replace_staged(staged, target)


def load_snapshot(path: Path, directory: Path):
    session = directory / "sessions" / uuid4().hex
    with ZipFile(path) as archive:
        names = set(archive.namelist())
        if (
            archive.comment != MAGIC
            or len(names) != len(archive.infolist())
            or not {MANIFEST, DRAFTS} <= names
            or any(
                info.compress_type != ZIP_STORED or info.file_size != info.compress_size
                for info in archive.infolist()
            )
            or any(archive.getinfo(name).file_size > MAX_METADATA for name in (MANIFEST, DRAFTS))
        ):
            raise ValueError("Invalid UniScan project")
        manifest = json.loads(archive.read(MANIFEST))
        drafts = json.loads(archive.read(DRAFTS))
        ids, required = _assets(manifest)
        if not required <= names:
            raise ValueError("Incomplete project")
        _relocate(manifest, drafts, session)
        if drafts.get("legacyRecovery"):
            with archive.open(LEGACY) as source, (directory / LEGACY).open("xb") as output:
                shutil.copyfileobj(source, output)
            names.remove(LEGACY)
        (session / "pages").mkdir(parents=True)
        for name in names - {MANIFEST, DRAFTS}:
            if not ASSET.fullmatch(name) or name.split("/")[1] not in ids:
                raise ValueError("Invalid project asset")
            target = session / name
            target.parent.mkdir(exist_ok=True)
            with archive.open(name) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output)
        for name, data in ((MANIFEST, manifest), (DRAFTS, drafts)):
            (directory / name).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

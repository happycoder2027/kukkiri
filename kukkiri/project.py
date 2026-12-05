"""Projects: one folder that holds everything kukkiri makes for a set of videos.

A project never writes next to the source videos. Its folder looks like::

    MyProject.kukkiri/
      project.json          videos (path + fingerprint), cuts, chosen masks, settings
      masks/<video id>/     mask files and variants for one video
      cache/<video id>/     render cache, detection progress, review previews
      checkpoints/<video id>/  recovery checkpoints
      work/                 split-job folders while a restore runs
      output/               default output folder
      logs/

The active project is process-wide. The GUI activates one; worker processes
find it through the ``KUKKIRI_PROJECT`` environment variable (or ``--project``
on the command line). With no active project every path falls back to the old
per-video sibling files, so plain CLI use keeps working unchanged.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

SUFFIX = ".kukkiri"
FILE = "project.json"
SCHEMA = 1
ENV = "KUKKIRI_PROJECT"
MASK_SUFFIX = ".kukkiri-masks.json"
JOB_SUFFIX = ".kukkiri-job"


class ProjectError(ValueError):
    pass


def _key(path) -> str:
    return os.path.normcase(str(Path(path).expanduser().absolute()))


def video_id(path) -> str:
    """Stable folder name for one video: readable stem plus a path digest."""
    path = Path(path).expanduser().absolute()
    stem = re.sub(r"[^\w-]+", "-", path.stem).strip("-_")[:40] or "video"
    return f"{stem}-{hashlib.sha256(_key(path).encode('utf-8')).hexdigest()[:8]}"


def fingerprint(path) -> dict | None:
    try:
        info = Path(path).stat()
    except OSError:
        return None
    return {"size": info.st_size, "mtime_ns": info.st_mtime_ns}


def _atomic_json(path: Path, data) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class Project:
    def __init__(self, root, data: dict) -> None:
        self.root = Path(root).absolute()
        self.data = data

    # ---- files -------------------------------------------------------------
    @classmethod
    def create(cls, root, name: str | None = None) -> "Project":
        root = Path(root).expanduser().absolute()
        if (root / FILE).exists():
            raise ProjectError(f"{root} already holds a project")
        if root.exists() and any(root.iterdir()):
            raise ProjectError(f"{root} is not empty")
        root.mkdir(parents=True, exist_ok=True)
        title = name or (root.name[:-len(SUFFIX)] if root.name.endswith(SUFFIX) else root.name)
        project = cls(root, {"schema": SCHEMA, "name": title, "settings": {}, "videos": []})
        project.save()
        return project

    @classmethod
    def open(cls, root) -> "Project":
        root = Path(root).expanduser().absolute()
        if root.is_file() and root.name == FILE:
            root = root.parent
        try:
            data = json.loads((root / FILE).read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise ProjectError(f"{root} is not a kukkiri project") from None
        except (OSError, ValueError) as error:
            raise ProjectError(f"cannot read {root / FILE}: {error}") from error
        if not isinstance(data, dict) or not isinstance(data.get("schema"), int):
            raise ProjectError(f"{root / FILE} is not a kukkiri project")
        if data["schema"] > SCHEMA:
            raise ProjectError(f"{root.name} was made by a newer kukkiri")
        data.setdefault("name", root.name)
        if not isinstance(data.get("settings"), dict):
            data["settings"] = {}
        if not isinstance(data.get("videos"), list):
            data["videos"] = []
        data["videos"] = [v for v in data["videos"]
                          if isinstance(v, dict) and isinstance(v.get("id"), str) and isinstance(v.get("path"), str)]
        return cls(root, data)

    def save(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        _atomic_json(self.root / FILE, self.data)

    @property
    def name(self) -> str:
        return str(self.data.get("name") or self.root.name)

    # ---- videos ------------------------------------------------------------
    @property
    def videos(self) -> list[dict]:
        return self.data["videos"]

    def find(self, path) -> dict | None:
        key = _key(path)
        return next((v for v in self.videos if _key(v["path"]) == key), None)

    def entry(self, vid: str) -> dict | None:
        return next((v for v in self.videos if v["id"] == vid), None)

    def add(self, path, *, save: bool = True) -> dict:
        found = self.find(path)
        if found is not None:
            return found
        path = Path(path).expanduser().absolute()
        # A video removed from the queue earlier gets its cuts, mask choice
        # and settings back when it is added again.
        removed = self.data.get("removed") or {}
        for old_id, old in list(removed.items()):
            if _key(old.get("path", "")) == _key(path) and self.entry(old_id) is None:
                del removed[old_id]
                old["fingerprint"] = fingerprint(path)
                self.videos.append(old)
                if save:
                    self.save()
                return old
        vid, n = video_id(path), 2
        taken = {v["id"] for v in self.videos}
        while vid in taken:
            vid, n = f"{video_id(path)}-{n}", n + 1
        entry = {"id": vid, "path": str(path), "fingerprint": fingerprint(path),
                 "start": "", "duration": "", "masks": None, "settings": {}}
        self.videos.append(entry)
        if save:
            self.save()
        return entry

    def remove(self, vid: str, *, delete_files: bool = False) -> None:
        entry = self.entry(vid)
        self.data["videos"] = [v for v in self.videos if v["id"] != vid]
        removed = self.data.setdefault("removed", {})
        if entry is not None and not delete_files:
            removed[vid] = entry
        else:
            removed.pop(vid, None)
        self.save()
        if delete_files:
            for kind in ("masks", "cache", "checkpoints"):
                shutil.rmtree(self.root / kind / vid, ignore_errors=True)

    def reorder(self, ids: list[str]) -> None:
        order = {vid: i for i, vid in enumerate(ids)}
        self.videos.sort(key=lambda v: order.get(v["id"], len(order)))
        self.save()

    def relink(self, vid: str, path) -> dict:
        """Point an entry at a moved video. Its folders keep the same id."""
        entry = self.entry(vid)
        if entry is None:
            raise ProjectError(f"no video {vid} in this project")
        entry["path"] = str(Path(path).expanduser().absolute())
        entry["fingerprint"] = fingerprint(path)
        self.save()
        return entry

    def same_video(self, entry: dict, path=None) -> bool:
        """True when the file still has the size/time recorded when it was added."""
        now = fingerprint(path or entry["path"])
        return now is not None and now == entry.get("fingerprint")

    def missing(self) -> list[dict]:
        return [v for v in self.videos if not Path(v["path"]).is_file()]

    # ---- per-video data ----------------------------------------------------
    def update(self, path_or_entry, **values) -> dict:
        entry = path_or_entry if isinstance(path_or_entry, dict) else self.add(path_or_entry, save=False)
        entry.update(values)
        self.save()
        return entry

    def mask_path(self, entry: dict) -> Path | None:
        """The mask file chosen for a video, stored relative to the project when inside it."""
        value = entry.get("masks")
        if not value:
            return None
        path = Path(value)
        return path if path.is_absolute() else self.root / path

    def set_mask_path(self, entry: dict, path) -> None:
        if path is None:
            entry["masks"] = None
        else:
            path = Path(path).absolute()
            try:
                entry["masks"] = path.relative_to(self.root).as_posix()
            except ValueError:
                entry["masks"] = str(path)
        self.save()

    def video_settings(self, entry: dict) -> dict:
        """The project defaults overlaid with this video's own choices."""
        merged = {k: v for k, v in self.data["settings"].items() if k in VIDEO_KEYS}
        merged.update(entry.get("settings") or {})
        return merged

    def set_video_settings(self, entry: dict, values: dict) -> None:
        entry["settings"] = {k: copy.deepcopy(v) for k, v in values.items() if k in VIDEO_KEYS}
        self.save()

    # ---- project settings --------------------------------------------------
    def setting(self, key: str, default=None):
        return self.data["settings"].get(key, default)

    def set_setting(self, key: str, value, *, save: bool = True) -> None:
        if self.data["settings"].get(key, object()) == value:
            return
        self.data["settings"][key] = value
        if save:
            self.save()

    # ---- folders -----------------------------------------------------------
    def folder(self, kind: str, vid: str | None = None) -> Path:
        return self.root / kind / vid if vid else self.root / kind

    def video_folder(self, kind: str, source) -> Path:
        entry = self.find(source)
        return self.folder(kind, entry["id"] if entry else video_id(source))

    @property
    def output_dir(self) -> Path:
        return self.root / "output"

    @property
    def log_dir(self) -> Path:
        return self.root / "logs"


# Settings that belong to one video (detection and mask choices). The project
# keeps defaults for them; the mask reviewer edits each video's own copy.
VIDEO_KEYS = frozenset({
    "detector_backend", "detector_weights", "sensitivity", "custom_confidence", "confidence",
    "gap", "min_track_length", "mask_padding",
})

# Settings stored in the project file. Everything else (language, theme, GPU,
# memory limits, model folders, update choices) stays app-wide.
PROJECT_KEYS = VIDEO_KEYS | frozenset({
    "model", "codec", "quality", "outdir", "vr", "max_1080p", "keep_fps", "previews",
    "full_frame", "temporal_smoothing", "small_object_boost", "skip_check",
    "render_cache", "render_cache_gb", "checkpoint", "checkpoint_seconds",
})


# ---- the active project ----------------------------------------------------
_active: Project | None = None
_active_env: str | None = None


def activate(project: Project | None) -> None:
    """Make ``project`` the one every path helper uses, here and in child processes."""
    global _active, _active_env
    _active = project
    if project is None:
        os.environ.pop(ENV, None)
        _active_env = None
    else:
        os.environ[ENV] = _active_env = str(project.root)


def active() -> Project | None:
    global _active, _active_env
    wanted = os.environ.get(ENV) or None
    if wanted != _active_env:
        _active_env = wanted
        _active = None
        if wanted:
            try:
                _active = Project.open(wanted)
            except ProjectError:
                _active = None
    return _active


def cache_dir(source) -> Path:
    """Render cache, detection progress and review previews for one video."""
    project = active()
    if project is not None:
        return project.video_folder("cache", source)
    source = Path(source).expanduser().absolute()
    return source.with_name(source.name + ".kukkiri-cache")


def checkpoint_dir(source) -> Path:
    project = active()
    if project is not None:
        return project.video_folder("checkpoints", source)
    source = Path(source).expanduser().absolute()
    return source.with_name(source.name + ".kukkiri-checkpoints")


def mask_dir(source) -> Path:
    project = active()
    if project is not None:
        return project.video_folder("masks", source)
    return Path(source).expanduser().absolute().parent


def default_mask_path(source) -> Path:
    return mask_dir(source) / (Path(source).stem + MASK_SUFFIX)


def job_dir(dst) -> Path:
    dst = Path(dst).expanduser().absolute()
    project = active()
    if project is not None:
        digest = hashlib.sha256(_key(dst).encode("utf-8")).hexdigest()[:12]
        return project.folder("work", digest) / (dst.name + JOB_SUFFIX)
    return dst.with_name(dst.name + JOB_SUFFIX)


# ---- importing old sibling files ----------------------------------------------
def legacy_files(source) -> dict[str, list[Path]]:
    """Old files kukkiri left beside ``source`` that a project can take over."""
    source = Path(source).expanduser().absolute()
    found: dict[str, list[Path]] = {"masks": [], "cache": [], "checkpoints": []}
    pattern = re.compile(re.escape(source.stem) + r"(?:\.[\w-]+)?\.kukkiri-masks\.json(?:\.bak)?", re.IGNORECASE)
    try:
        names = os.listdir(source.parent)
    except OSError:
        return found
    for name in names:
        if pattern.fullmatch(name):
            found["masks"].append(source.parent / name)
    for kind, suffix in (("cache", ".kukkiri-cache"), ("checkpoints", ".kukkiri-checkpoints")):
        path = source.with_name(source.name + suffix)
        if path.is_dir() and not path.is_symlink():
            found[kind].append(path)
    for paths in found.values():
        paths.sort(key=lambda p: p.name.casefold())
    return found


def import_legacy(project: Project, source) -> dict[str, int]:
    """Move a video's old sibling files into the project. Returns counts moved."""
    entry = project.add(source)
    found = legacy_files(source)
    moved = {kind: 0 for kind in found}
    masks_to = project.folder("masks", entry["id"])
    old_active = project.mask_path(entry)
    for path in found["masks"]:
        masks_to.mkdir(parents=True, exist_ok=True)
        target = masks_to / path.name
        if target.exists():
            continue
        shutil.move(str(path), str(target))
        moved["masks"] += 1
        if old_active is not None and _key(old_active) == _key(path):
            project.set_mask_path(entry, target)
    for kind in ("cache", "checkpoints"):
        for path in found[kind]:
            target = project.folder(kind, entry["id"])
            if target.exists() and any(target.iterdir()):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                target.rmdir()
            shutil.move(str(path), str(target))
            moved[kind] += 1
    if project.mask_path(entry) is None:
        default = masks_to / (Path(source).stem + MASK_SUFFIX)
        if default.is_file():
            project.set_mask_path(entry, default)
    return moved

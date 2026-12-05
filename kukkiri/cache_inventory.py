"""Read cache and saved-project file metadata without decoding or loading masks."""
from dataclasses import dataclass
import os
from pathlib import Path
import re
import stat


@dataclass(frozen=True)
class Usage:
    count: int
    size: int


@dataclass(frozen=True)
class MaskFile:
    path: Path
    size: int
    active: bool


@dataclass(frozen=True)
class VideoInventory:
    source: Path
    render_root: Path
    render: Usage | None
    detection: Usage | None
    masks: tuple[MaskFile, ...]


def _key(path):
    return os.path.normcase(str(path.absolute()))


def _managed_usage(folder, group):
    names = set()
    size = 0
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                name = group(entry.name)
                if not name:
                    continue
                try:
                    info = entry.stat(follow_symlinks=False)
                except FileNotFoundError:
                    continue  # An active worker can replace files during refresh.
                if stat.S_ISREG(info.st_mode):
                    names.add(name)
                    size += info.st_size
    except FileNotFoundError:
        return Usage(0, 0)
    except OSError:
        return None
    return Usage(len(names), size)


def _mask_files(source, active, siblings):
    # These are the editor's default and detector-variant filenames. The
    # active project can also have a custom name or live in another folder.
    pattern = re.compile(re.escape(source.stem) + r'(?:\.[a-zA-Z0-9_-]+)?\.kukkiri-masks\.json', re.IGNORECASE)
    from kukkiri import project
    folder = project.mask_dir(source)
    candidates = [folder / name for name in siblings if pattern.fullmatch(name)]
    if active is not None:
        candidates.append(active)
    files = []
    for path in {_key(path): path for path in candidates}.values():
        try:
            info = path.stat()
        except OSError:
            continue
        if stat.S_ISREG(info.st_mode):
            files.append(MaskFile(path, info.st_size, active is not None and _key(path) == _key(active)))
    return tuple(sorted(files, key=lambda item: (not item.active, item.path.name.casefold())))


def inspect(targets):
    from kukkiri import detection_checkpoint, project, render_cache

    render_sizes = {}
    siblings = {}
    result = []
    for source, active in targets:
        root = render_cache.default_dir(source).absolute()
        if root not in render_sizes:
            render_sizes[root] = _managed_usage(root, lambda name: name if render_cache.is_managed_file(name) else None)
        folder = project.mask_dir(source)
        if folder not in siblings:
            try:
                siblings[folder] = os.listdir(folder)
            except OSError:
                siblings[folder] = []
        detection = _managed_usage(detection_checkpoint._journal_root(detection_checkpoint.default_dir(source)),
                                   detection_checkpoint.journal_name)
        result.append(VideoInventory(source, root, render_sizes[root], detection,
                                     _mask_files(source, active, siblings[folder])))
    return tuple(result)


def totals(rows):
    def size(usage):
        return sum(item.size for item in usage) if all(item is not None for item in usage) else None

    render = {_key(row.render_root): row.render for row in rows}
    masks = {_key(mask.path) for row in rows for mask in row.masks}
    return size(list(render.values())), size([row.detection for row in rows]), len(masks)

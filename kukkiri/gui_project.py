"""Main-window glue for projects: settings routing, recent projects, startup."""

from __future__ import annotations

import json
from pathlib import Path

from kukkiri import project as kproject

RECENT_KEY = "recent_projects"
RECENT_MAX = 8


class ProjectSettings:
    """QSettings for app-wide keys; the project file for project keys.

    Project keys are also written to QSettings, where they become the
    defaults for the next new project. A project copies those defaults when
    it is first opened, so changing one project never changes another.
    """

    def __init__(self, app, project: kproject.Project) -> None:
        self.app, self.project = app, project
        seeded = False
        for key in kproject.PROJECT_KEYS:
            if key not in project.data["settings"] and app.contains(key):
                project.set_setting(key, app.value(key), save=False)
                seeded = True
        if seeded:
            project.save()

    def value(self, key, default=None):
        if key in kproject.PROJECT_KEYS:
            found = self.project.setting(key)
            if found is not None:
                return found
        return self.app.value(key, default)

    def setValue(self, key, value) -> None:
        if key in kproject.PROJECT_KEYS:
            self.project.set_setting(key, value)
        self.app.setValue(key, value)

    def remove(self, key) -> None:
        if key in kproject.PROJECT_KEYS and key in self.project.data["settings"]:
            del self.project.data["settings"][key]
            self.project.save()
        self.app.remove(key)

    def contains(self, key) -> bool:
        return (key in kproject.PROJECT_KEYS and key in self.project.data["settings"]) or self.app.contains(key)

    def __getattr__(self, name):
        return getattr(self.app, name)


def default_root() -> Path:
    from PySide6.QtCore import QStandardPaths

    base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation) or str(Path.home())
    return Path(base) / "kukkiri" / ("My project" + kproject.SUFFIX)


def recent(settings) -> list[Path]:
    try:
        values = json.loads(settings.value(RECENT_KEY, "") or "[]")
    except (TypeError, ValueError):
        values = []
    seen, result = set(), []
    for value in values if isinstance(values, list) else []:
        path = Path(str(value))
        key = kproject._key(path)
        if key not in seen and (path / kproject.FILE).is_file():
            seen.add(key)
            result.append(path)
    return result[:RECENT_MAX]


def remember(settings, project: kproject.Project) -> None:
    paths = [project.root] + [p for p in recent(settings) if kproject._key(p) != kproject._key(project.root)]
    settings.setValue(RECENT_KEY, json.dumps([str(p) for p in paths[:RECENT_MAX]], ensure_ascii=False))
    settings.sync()


def startup_project(settings) -> kproject.Project:
    """The most recent project that still opens, else the default one."""
    for path in recent(settings):
        try:
            return kproject.Project.open(path)
        except kproject.ProjectError:
            continue
    root = default_root()
    if (root / kproject.FILE).is_file():
        return kproject.Project.open(root)
    return kproject.Project.create(root, "My project")

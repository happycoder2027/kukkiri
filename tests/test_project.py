"""Projects keep every generated file out of the source video's folder."""
import json
import os
from pathlib import Path

import pytest

from kukkiri import project as kp


@pytest.fixture
def clean_env(monkeypatch):
    monkeypatch.delenv(kp.ENV, raising=False)
    kp.activate(None)
    yield
    kp.activate(None)


@pytest.fixture
def video(tmp_path):
    folder = tmp_path / "videos"
    folder.mkdir()
    path = folder / "clip one.mp4"
    path.write_bytes(b"not really a video")
    return path


def test_without_a_project_paths_stay_next_to_the_video(clean_env, video):
    assert kp.cache_dir(video) == video.with_name(video.name + ".kukkiri-cache")
    assert kp.checkpoint_dir(video) == video.with_name(video.name + ".kukkiri-checkpoints")
    assert kp.default_mask_path(video) == video.with_name("clip one.kukkiri-masks.json")
    out = video.with_name("clip one.kukkiri-v4.mp4")
    assert kp.job_dir(out) == out.with_name(out.name + ".kukkiri-job")


def test_active_project_owns_every_generated_path(clean_env, tmp_path, video):
    from kukkiri import detection_checkpoint, mask_review, render_cache, render_preview, split

    proj = kp.Project.create(tmp_path / "Demo.kukkiri")
    entry = proj.add(video)
    kp.activate(proj)
    vid = entry["id"]
    assert render_cache.default_dir(video) == proj.root / "cache" / vid
    assert detection_checkpoint.default_dir(video) == proj.root / "cache" / vid / "detection-progress-v1"
    assert render_preview.folder(video) == proj.root / "cache" / vid / "rendered-preview-v1"
    assert kp.checkpoint_dir(video) == proj.root / "checkpoints" / vid
    assert kp.default_mask_path(video) == proj.root / "masks" / vid / "clip one.kukkiri-masks.json"
    assert mask_review.variant_path(video, "rf detr").parent == proj.root / "masks" / vid
    job = split.job_dir(proj.output_dir / "clip one.kukkiri-v4.mp4")
    assert job.name == "clip one.kukkiri-v4.mp4.kukkiri-job" and proj.root / "work" in job.parents
    assert sorted(os.listdir(video.parent)) == ["clip one.mp4"]


def test_child_processes_find_the_project_through_the_environment(clean_env, tmp_path, video):
    proj = kp.Project.create(tmp_path / "Demo.kukkiri")
    vid = proj.add(video)["id"]
    kp.activate(proj)
    assert os.environ[kp.ENV] == str(proj.root)
    kp._active = None
    kp._active_env = None
    assert kp.cache_dir(video) == proj.root / "cache" / vid


def test_moved_video_keeps_its_folders(clean_env, tmp_path, video):
    proj = kp.Project.create(tmp_path / "Demo.kukkiri")
    entry = proj.add(video)
    moved = tmp_path / "elsewhere.mp4"
    video.rename(moved)
    assert proj.missing() == [entry]
    proj.relink(entry["id"], moved)
    kp.activate(kp.Project.open(proj.root))
    assert kp.cache_dir(moved) == proj.root / "cache" / entry["id"]
    assert proj.same_video(entry)


def test_project_file_round_trips_cuts_masks_and_settings(clean_env, tmp_path, video):
    proj = kp.Project.create(tmp_path / "Demo.kukkiri")
    entry = proj.add(video)
    proj.update(entry, start="0:10", duration="5")
    proj.set_mask_path(entry, proj.root / "masks" / entry["id"] / "clip one.kukkiri-masks.json")
    proj.set_setting("model", "kiyo-v4")
    proj.set_setting("sensitivity", "high")
    proj.set_video_settings(entry, {"sensitivity": "low", "gap": 9, "codec": "ignored"})
    data = json.loads((proj.root / kp.FILE).read_text(encoding="utf-8"))
    assert data["videos"][0]["masks"] == f"masks/{entry['id']}/clip one.kukkiri-masks.json"
    again = kp.Project.open(proj.root)
    e = again.entry(entry["id"])
    assert (e["start"], e["duration"]) == ("0:10", "5")
    assert again.mask_path(e) == proj.root / "masks" / entry["id"] / "clip one.kukkiri-masks.json"
    assert again.video_settings(e) == {"sensitivity": "low", "gap": 9}
    assert again.setting("model") == "kiyo-v4"


def test_create_refuses_a_folder_with_other_files(clean_env, tmp_path):
    (tmp_path / "busy").mkdir()
    (tmp_path / "busy" / "x.txt").write_text("x")
    with pytest.raises(kp.ProjectError):
        kp.Project.create(tmp_path / "busy")
    with pytest.raises(kp.ProjectError):
        kp.Project.open(tmp_path / "busy")


def test_reorder_and_remove(clean_env, tmp_path, video):
    other = video.with_name("b.mp4")
    other.write_bytes(b"x")
    proj = kp.Project.create(tmp_path / "Demo.kukkiri")
    a, b = proj.add(video), proj.add(other)
    (proj.root / "cache" / a["id"]).mkdir(parents=True)
    proj.reorder([b["id"], a["id"]])
    assert [v["id"] for v in kp.Project.open(proj.root).videos] == [b["id"], a["id"]]
    proj.remove(a["id"], delete_files=True)
    assert not (proj.root / "cache" / a["id"]).exists()
    assert [v["id"] for v in proj.videos] == [b["id"]]


def test_import_moves_old_sibling_files_into_the_project(clean_env, tmp_path, video):
    masks = video.with_name("clip one.kukkiri-masks.json")
    masks.write_text("{}")
    variant = video.with_name("clip one.yolo.kukkiri-masks.json")
    variant.write_text("{}")
    cache = video.with_name(video.name + ".kukkiri-cache")
    (cache / "detection-progress-v1").mkdir(parents=True)
    (cache / "detection-progress-v1" / "x").write_bytes(b"1")
    unrelated = video.with_name("other.kukkiri-masks.json")
    unrelated.write_text("{}")
    proj = kp.Project.create(tmp_path / "Demo.kukkiri")
    moved = kp.import_legacy(proj, video)
    assert moved == {"masks": 2, "cache": 1, "checkpoints": 0}
    entry = proj.find(video)
    assert proj.mask_path(entry) == proj.root / "masks" / entry["id"] / "clip one.kukkiri-masks.json"
    assert (proj.root / "cache" / entry["id"] / "detection-progress-v1" / "x").read_bytes() == b"1"
    assert sorted(os.listdir(video.parent)) == ["clip one.mp4", "other.kukkiri-masks.json"]


def test_cli_project_option_sends_outputs_to_the_project(clean_env, tmp_path, video):
    from kukkiri import cli

    folder = tmp_path / "Cli.kukkiri"
    args = cli.parser().parse_args(["--project", str(folder), "restore", str(video)])
    assert args.project == str(folder)
    kp.activate(kp.Project.create(folder))
    assert cli._default_outdir(video) == folder / "output"
    kp.activate(None)
    assert cli._default_outdir(video) == video.parent

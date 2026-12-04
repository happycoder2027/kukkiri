"""Cache controls use generated identities and mocked workers; no media is decoded."""
import os,sys
from types import SimpleNamespace
import pytest
from kukkiri import cli

gui=pytest.importorskip("kukkiri.gui")


@pytest.fixture
def window(tmp_path,monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM","offscreen")
    from PySide6.QtCore import QCoreApplication,QEvent,QSettings
    from PySide6.QtWidgets import QApplication
    app=QApplication.instance() or QApplication([])
    settings=QSettings(str(tmp_path/"settings.ini"),QSettings.Format.IniFormat)
    monkeypatch.setattr(gui,"QSettings",lambda *a:settings)
    monkeypatch.setattr(gui,"_nvidia_gpus",lambda:[])
    monkeypatch.setattr(gui.MainWindow,"_check_update",lambda self:None)
    w=gui.MainWindow()
    yield w
    w.proc=None
    w.close(); app.processEvents(); w.deleteLater()
    QCoreApplication.sendPostedEvents(None,QEvent.Type.DeferredDelete)


def start_worker(w,tmp_path,monkeypatch):
    calls=[]
    monkeypatch.setattr(gui.QProcess,"start",lambda self,program,args:calls.append(args))
    source=tmp_path/"generated-identity.mp4"; source.write_bytes(b"generated metadata only")
    w.add_files([str(source)]); w._next()
    return calls[0]


def test_cache_default_is_enabled_and_uses_cli_defaults(window,tmp_path,monkeypatch):
    assert window.render_cache.isChecked() and window.render_cache_gb.value()==10.
    args=start_worker(window,tmp_path,monkeypatch)
    assert "--no-render-cache" not in args and "--render-cache-gb" not in args
    assert window.clear_render_cache.isEnabled()  # Details remain readable during a render.


def test_cache_preferences_persist_and_reach_worker(window,tmp_path,monkeypatch):
    window.render_cache.setChecked(False)
    window.render_cache_gb.setValue(2.5)
    assert window.settings.value("render_cache")=="false"
    assert float(window.settings.value("render_cache_gb"))==2.5
    args=start_worker(window,tmp_path,monkeypatch)
    assert "--no-render-cache" in args
    assert args[args.index("--render-cache-gb")+1]=="2.5"


def test_cache_controls_disable_for_full_frame_and_vr(window,tmp_path):
    assert not window.clear_render_cache.isEnabled()
    source=tmp_path/'generated-identity.mp4'; source.write_bytes(b'generated metadata only')
    window.add_files([str(source)]); window.table.selectRow(0)
    assert window.clear_render_cache.isEnabled()
    window.model.setCurrentIndex(window.model.findData("kiyo-ltx-v1"))
    window.full_frame.setChecked(True)
    assert not window.render_cache.isEnabled() and window.clear_render_cache.isEnabled()
    window.full_frame.setChecked(False)
    window.vr.setCurrentIndex(window.vr.findData("sbs"))
    assert not window.render_cache.isEnabled() and not window.render_cache_gb.isEnabled()
    window.vr.setCurrentIndex(window.vr.findData(""))
    assert window.render_cache.isEnabled() and window.clear_render_cache.isEnabled()


def test_clear_uses_managed_cache_and_refuses_during_render(window,tmp_path,monkeypatch):
    from kukkiri import project_io
    source=tmp_path/'generated-identity.mp4'; source.write_bytes(b'generated metadata only')
    window.add_files([str(source)]); window.table.selectRow(0)
    calls=[]
    class Cache:
        def __init__(self,root,max_bytes):
            assert root==tmp_path/"managed-cache" and max_bytes==10*2**30
            self.stats={"errors":0}
        def clear(self): calls.append("clear"); return 3
    def folder(path):
        assert path==source
        return tmp_path/'managed-cache'
    fake=SimpleNamespace(ClipCache=Cache,default_dir=folder)
    monkeypatch.setitem(sys.modules,"kukkiri.render_cache",fake)
    monkeypatch.setattr(project_io,"run_project_io",lambda parent,operation,message:operation())
    window._clear_render_cache()
    assert calls==["clear"] and window._status_key=="Render and detection caches cleared."
    window.proc=object(); window._update_requeue()
    window._clear_render_cache()
    assert calls==["clear"] and window.clear_render_cache.isEnabled()


def test_clear_only_selected_source_caches_and_deduplicates_override(window,tmp_path,monkeypatch):
    from kukkiri import detection_checkpoint,project_io,render_cache
    roots=[]
    databases=[]
    for name in ('a.mp4','b.mp4','c.mp4'):
        source=tmp_path/name; source.write_bytes(b'Generated identity only')
        window.add_files([str(source)])
        directory=detection_checkpoint.default_dir(source)
        directory.mkdir(parents=True)
        database=directory/('detection-'+'a'*64+'.sqlite3')
        database.write_bytes(b'Generated detection cache')
        databases.append(database)
    masks=tmp_path/'a.kukkiri-masks.json'; masks.write_bytes(b'Saved edits')
    monkeypatch.delenv('KUKKIRI_RENDER_CACHE_DIR',raising=False)
    monkeypatch.setattr(render_cache.ClipCache,'clear',lambda cache:roots.append(cache.root))
    monkeypatch.setattr(project_io,'run_project_io',lambda parent,operation,message:operation())
    window.table.setSelectionMode(gui.QAbstractItemView.SelectionMode.MultiSelection)
    window.table.selectRow(0); window.table.selectRow(2)
    window._clear_render_cache()
    assert roots==[tmp_path/'a.mp4.kukkiri-cache',tmp_path/'c.mp4.kukkiri-cache']
    assert [p.exists() for p in databases]==[False,True,False]
    assert masks.read_bytes()==b'Saved edits'
    roots.clear()
    monkeypatch.setenv('KUKKIRI_RENDER_CACHE_DIR',str(tmp_path/'override'))
    databases[0].write_bytes(b'Generated detection cache')
    window._clear_render_cache()
    assert roots==[tmp_path/'override']
    assert [p.exists() for p in databases]==[False,True,False]
    window.table.clearSelection(); window._clear_render_cache()
    assert roots==[tmp_path/'override'] and window.clear_render_cache.isEnabled()


def test_cache_details_shows_live_sizes_and_preserves_mask_projects_after_clear(window,tmp_path,monkeypatch):
    from PySide6.QtTest import QTest
    from kukkiri import detection_checkpoint,project_io,render_cache
    source=tmp_path/'generated.mp4'
    source.write_bytes(b'Generated identity only')
    active=tmp_path/'generated.kukkiri-masks.json'
    variant=tmp_path/'generated.lada-v4-fast.kukkiri-masks.json'
    other=tmp_path/'generated.other.video.kukkiri-masks.json'
    for path in (active,variant,other):
        path.write_bytes(b'Generated mask project')
    render=render_cache.default_dir(source)
    detection=detection_checkpoint.default_dir(source)
    detection.mkdir(parents=True)
    (render/('kukkiri-v1-'+'a'*64+'.kclip')).write_bytes(bytes(2048))
    (render/('plan-v1-'+'b'*64+'.kplan')).write_bytes(bytes(1024))
    checkpoint=detection/('detection-'+'c'*64+'.sqlite3')
    checkpoint.write_bytes(bytes(4096))
    checkpoint.with_name(checkpoint.name+'-wal').write_bytes(bytes(1024))

    window.add_files([str(source)])
    window.table.selectRow(0)
    window.advanced_btn.setChecked(True)

    def wait_for_summary(expected):
        for _ in range(60):
            if expected in window.cache_overview.text():
                return
            QTest.qWait(20)
        pytest.fail(window.cache_overview.text())

    wait_for_summary('5.0 KiB')
    assert '3.0 KiB' in window.cache_overview.text()
    monkeypatch.setattr(project_io,'run_project_io',lambda parent,operation,message:operation())

    def inspect_dialog(dialog):
        table=dialog.findChild(gui.QTableWidget)
        assert table.item(0,1).text()==gui.tr('{size} · {count} files',size='3.0 KiB',count=2)
        assert table.item(0,2).text()==gui.tr('{size} · {count} records',size='5.0 KiB',count=1)
        projects=table.item(0,3).text()
        assert active.name in projects and variant.name in projects and other.name not in projects
        assert gui.tr('In use') in projects
        button=next(b for b in dialog.findChildren(gui.QPushButton) if b.text()==gui.tr('Clear render and detection caches'))
        assert button.isEnabled()
        button.click()
        assert table.item(0,1).text()==gui.tr('{size} · {count} files',size='0 B',count=0)
        assert table.item(0,2).text()==gui.tr('{size} · {count} records',size='0 B',count=0)
        assert table.item(0,3).text()==projects and not button.isEnabled()
        assert any(label.text()==gui.tr('Render and detection caches cleared.') for label in dialog.findChildren(gui.QLabel))
        return gui.QDialog.DialogCode.Rejected

    monkeypatch.setattr(gui.QDialog,'exec',inspect_dialog)
    window.clear_render_cache.click()
    wait_for_summary('0 B')
    assert window.cache_overview.text().count('0 B')==2
    assert all(path.is_file() for path in (active,variant,other,source))


def test_inventory_counts_override_once_and_marks_custom_active_masks(tmp_path,monkeypatch):
    from kukkiri import cache_inventory
    shared=tmp_path/'shared-render-cache'; shared.mkdir()
    monkeypatch.setenv('KUKKIRI_RENDER_CACHE_DIR',str(shared))
    (shared/('kukkiri-v1-'+'b'*64+'.kclip')).write_bytes(bytes(1024))
    (shared/'unrelated.txt').write_bytes(bytes(1024))
    active=tmp_path/'custom-masks.json'; active.write_bytes(b'Generated mask project')
    rows=cache_inventory.inspect(((tmp_path/'one.mp4',active),(tmp_path/'two.mp4',None)))
    assert cache_inventory.totals(rows)==(1024,0,1)
    assert rows[0].masks==(cache_inventory.MaskFile(active,len(b'Generated mask project'),True),)
    assert rows[1].masks==()


@pytest.mark.parametrize("value",["nan","inf","-.1","0",".09","10001","bad"])
def test_cli_rejects_invalid_cache_budget_before_opening_media(value):
    with pytest.raises(SystemExit) as error:
        cli.main(["restore","not-opened.mp4","--render-cache-gb",value])
    assert error.value.code==2


def test_cli_passes_cache_configuration_to_restore(monkeypatch,tmp_path):
    from kukkiri import remaster
    monkeypatch.setattr(cli,"_RAN",[False])
    monkeypatch.setattr(cli,"_small_gpus",lambda args:False)
    monkeypatch.setattr(cli,"_split_gpus",lambda *args:None)
    monkeypatch.setattr(remaster,"RemasterConfig",lambda **kwargs:SimpleNamespace(**kwargs))
    args=SimpleNamespace(model="kiyo-v4",max_1080p=False,sensitivity="normal",keep_fps=False,
                         full_frame=False,codec="h264",threshold=None,ffmpeg="ffmpeg",previews=False,
                         no_render_cache=True,render_cache_dir=str(tmp_path/"generated-cache"),render_cache_gb=2.5)
    def restore(*a,config,**kwargs):
        assert config.render_cache is False and config.render_cache_gb==2.5
        assert config.render_cache_dir==str(tmp_path/"generated-cache")
        return SimpleNamespace(output="generated.mp4",frames_touched=1,frames=1,total_s=1)
    cli._run_remaster(restore,tmp_path/"generated.mp4",tmp_path/"generated-out.mp4",tmp_path,args)

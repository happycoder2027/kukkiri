import sys
from types import SimpleNamespace

from kukkiri.resource_monitor import Meters


def test_meters_report_gpu_vram_cpu_and_ram_with_independent_baselines(monkeypatch):
    ticks={'total':0}; closed=[]
    def times():
        ticks['total']+=10
        return SimpleNamespace(_asdict=lambda:{'user':ticks['total']*.4,'idle':ticks['total']*.6})
    nvml=SimpleNamespace(nvmlInit=lambda:None,nvmlShutdown=lambda:closed.append(True),
        nvmlDeviceGetHandleByIndex=lambda i:i,nvmlDeviceGetUtilizationRates=lambda h:SimpleNamespace(gpu=37),
        nvmlDeviceGetMemoryInfo=lambda h:SimpleNamespace(used=4*2**30,total=32*2**30))
    psutil=SimpleNamespace(cpu_times=times,virtual_memory=lambda:SimpleNamespace(percent=25,total=64*2**30,available=48*2**30))
    monkeypatch.setitem(sys.modules,'pynvml',nvml); monkeypatch.setitem(sys.modules,'psutil',psutil)
    first,second=Meters(0),Meters(0)
    assert first.text()==second.text()=='GPU 37%   VRAM 4.0/32 GB   CPU 40%   RAM 25% (16.0/64 GB)'
    first.close(); first.close(); second.close()
    assert len(closed)==2


def test_monitor_is_optional_when_telemetry_dependencies_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules,'pynvml',None); monkeypatch.setitem(sys.modules,'psutil',None)
    meter=Meters(); assert meter.text()==''
    meter.close()

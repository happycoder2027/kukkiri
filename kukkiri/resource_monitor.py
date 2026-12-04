"""Lightweight host/GPU telemetry shared by the queue and mask editor."""
from __future__ import annotations


class Meters:
    def __init__(self,gpu=0):
        self.gpu=None; self.nvml=None; self.psutil=None; self._previous=None
        try:
            import pynvml
            pynvml.nvmlInit(); self.nvml=pynvml
            self.gpu=pynvml.nvmlDeviceGetHandleByIndex(gpu)
        except Exception: pass
        try:
            import psutil
            self.psutil=psutil; self._cpu()
        except Exception: pass

    def _cpu(self):
        # Each panel needs its own baseline; cpu_percent(None) shares a
        # thread-local baseline and competing GUI timers can otherwise show 0%.
        times=self.psutil.cpu_times()._asdict()
        total=sum(v for k,v in times.items() if k not in ('guest','guest_nice'))
        idle=times.get('idle',0)+times.get('iowait',0)
        previous=self._previous; self._previous=(total,idle)
        if previous is None or total<=previous[0]: return 0.
        return max(0.,min(100.,100*(1-(idle-previous[1])/(total-previous[0]))))

    def text(self):
        parts=[]
        if self.gpu is not None:
            try:
                util=self.nvml.nvmlDeviceGetUtilizationRates(self.gpu).gpu
                mem=self.nvml.nvmlDeviceGetMemoryInfo(self.gpu)
                parts += [f'GPU {util}%',f'VRAM {mem.used/2**30:.1f}/{mem.total/2**30:.0f} GB']
            except Exception: pass
        if self.psutil is not None:
            try:
                ram=self.psutil.virtual_memory()
                parts += [f'CPU {self._cpu():.0f}%',f'RAM {ram.percent:.0f}% ({(ram.total-ram.available)/2**30:.1f}/{ram.total/2**30:.0f} GB)']
            except Exception: pass
        return '   '.join(parts)

    def close(self):
        if self.nvml is not None:
            try: self.nvml.nvmlShutdown()
            except Exception: pass
        self.nvml=self.gpu=None

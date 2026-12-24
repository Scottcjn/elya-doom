"""What it takes to run her, measured while she plays: processor, memory, graphics. Reads, never guesses."""
import ctypes as C
import glob
import os
import re
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TICK, PAGE = os.sysconf("SC_CLK_TCK"), os.sysconf("SC_PAGE_SIZE")


def first(path, key, sep=":"):
    try:
        with open(path) as f:
            return next(l.split(sep, 1)[1].strip() for l in f if l.startswith(key))
    except (OSError, StopIteration):
        return ""


def short(name):
    for x in ("NVIDIA ", "GeForce ", "AMD ", "(R)", "(TM)", "Laptop GPU", "w/ Radeon", "with Radeon", "Processor", "Graphics"):
        name = name.split(x)[0] if x.endswith("Radeon") else name.replace(x, "")
    return " ".join(re.sub(r"\d+-Core", "", name).split())


class Nvidia:
    class Use(C.Structure):
        _fields_ = [("gpu", C.c_uint), ("mem", C.c_uint)]

    class Mem(C.Structure):
        _fields_ = [("total", C.c_ulonglong), ("free", C.c_ulonglong), ("used", C.c_ulonglong)]

    class Proc(C.Structure):
        _fields_ = [("pid", C.c_uint), ("used", C.c_ulonglong), ("a", C.c_uint), ("b", C.c_uint)]

    def __init__(self):
        self.n = C.CDLL("libnvidia-ml.so.1")
        self.h = C.c_void_p()
        if self.n.nvmlInit_v2() or self.n.nvmlDeviceGetHandleByIndex_v2(0, C.byref(self.h)):
            raise OSError("no NVIDIA card")
        b = C.create_string_buffer(96)
        self.n.nvmlDeviceGetName(self.h, b, 96)
        self.name = short(b.value.decode())

    def read(self, pids):
        u, m, k, ps = self.Use(), self.Mem(), C.c_uint(64), (self.Proc * 64)()
        self.n.nvmlDeviceGetUtilizationRates(self.h, C.byref(u))
        self.n.nvmlDeviceGetMemoryInfo(self.h, C.byref(m))
        mine = 0
        if not self.n.nvmlDeviceGetComputeRunningProcesses_v3(self.h, C.byref(k), ps):
            mine = sum(p.used for p in ps[:k.value] if p.pid in pids)
        return mine, dict(gpu=self.name, gpu_busy=u.gpu, gpu_gb=mine / 2 ** 30, gpu_total=m.total / 2 ** 30)


class Radeon:
    """The Radeon she is really on: the driver counts every process's graphics memory, card by card."""
    KFD, DRM = "/sys/class/kfd/kfd", "/sys/class/drm"

    def __init__(self):
        self.cards = {}
        for p in glob.glob(self.KFD + "/topology/nodes/*/gpu_id"):
            d = f"{self.DRM}/renderD{first(p[:-6] + 'properties', 'drm_render_minor', ' ')}/device"
            if os.path.exists(d + "/mem_info_vram_total"):
                self.cards[open(p).read().strip()] = d
        if not self.cards:
            raise OSError("no Radeon")

    @staticmethod
    def num(path):
        try:
            return int(open(path).read())
        except (OSError, ValueError):  # a sleeping card does not answer
            return 0

    @staticmethod
    def name():
        try:  # as llama.cpp calls it; it is loaded already if she is on the card
            f = C.CDLL(os.path.join(ROOT, "build", "liblm.so"), mode=os.RTLD_NOW | os.RTLD_NOLOAD).lm_card
            f.restype = C.c_char_p
            return short(f().decode()) or "Radeon"
        except (OSError, AttributeError):
            return "Radeon"

    def read(self, pids):
        mine, d = max((sum(self.num(f"{self.KFD}/proc/{p}/vram_{i}") for p in pids), d) for i, d in self.cards.items())
        total = self.num(d + "/mem_info_vram_total")
        if mine > total:  # built into the processor: it borrows from the main memory
            total += self.num(d + "/mem_info_gtt_total")
        return mine, dict(gpu=self.name(), gpu_busy=self.num(d + "/gpu_busy_percent"), gpu_gb=mine / 2 ** 30, gpu_total=total / 2 ** 30)


class Gauge(threading.Thread):
    """pids() -> the processes that make her up. `now` holds the latest numbers; `worst` the highest seen."""

    def __init__(self, pids):
        super().__init__(daemon=True)
        self.pids, self.now, self.worst, self.sum, self.n = pids, {}, {}, 0, 0
        self.cpu = short(first("/proc/cpuinfo", "model name"))
        self.threads = os.cpu_count()
        self.cores_all = len({open(p).read() for p in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/topology/thread_siblings_list")}) or self.threads
        self.ram = int(first("/proc/meminfo", "MemTotal").split()[0]) / 2 ** 20
        self.cards = []
        for kind in (Nvidia, Radeon):
            try:
                self.cards.append(kind())
            except (OSError, IndexError):
                pass
        self.start()

    @staticmethod
    def usage(pid):
        try:
            f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
            return (int(f[11]) + int(f[12])) / TICK, int(f[21]) * PAGE
        except (OSError, IndexError):
            return 0, 0

    def run(self):
        last, t0, busy, shown, base = {}, time.time(), 0, 0, None
        while True:
            ids, t = self.pids(), time.time()
            u = {p: self.usage(p) for p in ids}
            cores = sum(c - last.get(p, c) for p, (c, _) in u.items()) / max(.1, t - t0)
            now = dict(cpu=self.cpu, threads=self.threads, cores_all=self.cores_all, cores=cores, ram_gb=sum(r for _, r in u.values()) / 2 ** 30, ram_total=self.ram)
            last, t0 = {p: c for p, (c, _) in u.items()}, t
            for card in self.cards:  # the one she is really on, if any
                try:
                    mine, g = card.read(ids)
                except OSError:
                    continue
                if mine:
                    now.update(g)
                    break
            busy = busy + .25 * (now.get("gpu_busy", 0) - busy)
            if t - shown < 1:
                time.sleep(.25)
                continue
            shown = t
            now["cores"] = (sum(c for c, _ in u.values()) - base[0]) / max(.1, t - base[1]) if base else cores
            base = sum(c for c, _ in u.values()), t
            now["gpu_busy"] = busy
            self.now = now
            for k in ("cores", "ram_gb", "gpu_busy", "gpu_gb"):
                self.worst[k] = max(self.worst.get(k, 0), now.get(k, 0))
            self.sum, self.n = self.sum + now["cores"], self.n + 1
            time.sleep(.25)

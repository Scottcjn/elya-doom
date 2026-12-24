"""The window and everything one hears, in real time, to a file or to a stream (rtmp://...)."""
import fcntl
import os
import subprocess
import threading
import time

import numpy as np


def encoder():
    have = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    for name, how in (("h264_nvenc", ["-preset", "p4", "-rc", "vbr", "-cq", "21", "-b:v", "8M", "-maxrate", "12M", "-bufsize", "16M"]), ("libx264", ["-preset", "veryfast", "-crf", "20"])):
        if f" {name} " in have and subprocess.run(["ffmpeg", "-v", "quiet", "-f", "lavfi", "-i", "color=s=640x360:d=0.2", "-c:v", name, "-f", "null", "-"]).returncode == 0:
            return ["-c:v", name] + how
    return ["-c:v", "mpeg4", "-q:v", "3"]


class OnAir(threading.Thread):
    def __init__(self, out, size, rate, fps=30):
        super().__init__(daemon=True)
        self.fps, self.rate, self.pic, self.on = fps, rate, bytes(size[0] * size[1] * 3), True
        self.mix, self.lock, self.bed, self.bed_gain, self.bed_now = [], threading.Lock(), None, 0, 0.
        r, self.snd = os.pipe()
        for room in (1 << 20, 1 << 17, 1 << 15):  # room for a few seconds, so that sound and picture never wait for each other
            try:
                fcntl.fcntl(self.snd, 1031, room)
                break
            except OSError:
                pass  # so many pipes are open on this computer that Linux gives out no big ones
        live, raw = "://" in out, ["-probesize", "32", "-analyzeduration", "0", "-thread_queue_size", "512"]
        self.p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", *raw, "-f", "s16le", "-ar", str(rate), "-ac", "2", "-i", f"pipe:{r}",
                                   *raw, "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "pipe:0", "-map", "1:v", "-map", "0:a", *encoder(), "-g", str(2 * fps), "-pix_fmt", "yuv420p",
                                   "-c:a", "aac", "-b:a", "160k", "-ar", "48000", *(["-f", "flv"] if live else ["-movflags", "+faststart"]), out], stdin=subprocess.PIPE, pass_fds=(r,))
        os.close(r)
        self.t0 = time.time()
        self.start()

    def play(self, a, gain=1.):
        """a: stereo int16, heard from now on. Returns something that hush() understands."""
        s = [int((time.time() - self.t0) * self.rate) + self.rate // self.fps, a, gain]
        with self.lock:
            self.mix.append(s)
        return s

    def music(self, a, loop):
        """A song that goes on for ever: at its end it returns to sample `loop`. None: silence."""
        self.bed = None if a is None else (int((time.time() - self.t0) * self.rate), a, loop)

    def hush(self, s):
        with self.lock:
            if s in self.mix:
                s[1] = s[1][:max(0, int((time.time() - self.t0) * self.rate) - s[0])]

    def paced(self, make):
        """Call make(n) for picture number n, each when it is due. Sound and picture have a thread each: neither may hold up the other."""
        n = 0
        try:
            while self.on:
                d = self.t0 + n / self.fps - time.time()
                if d > 0:
                    time.sleep(d)
                make(n)
                n += 1
        except (OSError, ValueError):
            self.on = False  # the other end is gone

    def run(self):
        threading.Thread(target=self.paced, args=(self.sound,), daemon=True).start()
        self.paced(lambda n: self.p.stdin.write(self.pic))

    def sound(self, n):
        k = self.rate // self.fps
        b, at = np.zeros((k, 2), np.float32), n * k
        with self.lock:
            self.mix = [s for s in self.mix if s[0] + len(s[1]) > at]
            for s0, a, g in self.mix:
                i, j = max(s0, at), min(s0 + len(a), at + k)
                if i < j:
                    b[i - at:j - at] += a[i - s0:j - s0] * g
        bed = self.bed
        if bed:
            i = np.arange(at, at + k) - bed[0]
            over = i >= len(bed[1])
            i[over] = bed[2] + (i[over] - len(bed[1])) % (len(bed[1]) - bed[2])
            ramp = np.linspace(self.bed_now, self.bed_gain, k)[:, None]  # up and down gently
            b += np.where(i[:, None] >= 0, bed[1][np.maximum(i, 0)], 0) * ramp
            self.bed_now = self.bed_gain
        os.write(self.snd, b.clip(-32768, 32767).astype("<i2").tobytes())

    def stop(self):
        self.on = False
        self.join(3)
        os.close(self.snd)
        self.p.stdin.close()
        self.p.wait(60)

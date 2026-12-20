r"""
B210 Airband Listener - VHF air-band (118-137 MHz, AM) receiver with live speech-to-text.

Receive only: this program never transmits. Antenna on RF A RX2.

    python airband.py              live, needs the B210 and a VHF antenna
    python airband.py --sim        simulation: synthetic transmissions, simulated transcripts
    python airband.py --sim --wav clip.wav   simulation that replays a real recording on one channel
    python airband.py --sim --selftest       render the screen to PNG and exit

The B210 captures one wide slice of the band (up to 20 MHz) and every channel in the chosen group is
demodulated at the same time. Each transmission becomes one clip, which Whisper turns into text; the
key items (callsign, runway, flight level, QNH, squawk...) are pulled out and shown on screen.
"""
import os
import sys
import time
import json
import queue
import threading
import textwrap
import argparse
import collections
import numpy as np

import airband_dsp as dsp
import airband_stt as stt

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--sim", action="store_true")
ap.add_argument("--selftest", action="store_true")
ap.add_argument("--wav", default=None, help="SIM: a recording (wav) to replay on one channel")
ARGS = ap.parse_args()
SIM, SELFTEST = ARGS.sim, ARGS.selftest

import matplotlib
if SELFTEST:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, RadioButtons, Slider
from matplotlib.patches import Rectangle

# ---------------------------------------------------------------- configuration
CFG_PATH = os.path.join(HERE, "config.json")
CFG = {"group": None, "rx_gain": 60.0, "squelch_db": 6.0, "stt_model": "small", "language": "it+en",
       "audio": True, "save_audio": False, "channels_file": "channels_milano.json"}
try:
    with open(CFG_PATH, encoding="utf-8") as f:
        CFG.update(json.load(f))
except Exception:
    pass


def save_cfg():
    """Write back only what the app itself changes, keeping anything edited in the file meanwhile."""
    try:
        cur = {}
        try:
            with open(CFG_PATH, encoding="utf-8") as f:
                cur = json.load(f)
        except Exception:
            cur = dict(CFG)
        for k in ("group", "rx_gain", "squelch_db"):
            cur[k] = CFG[k]
        for k, v in CFG.items():
            cur.setdefault(k, v)
        with open(CFG_PATH, "w", encoding="utf-8") as f:
            json.dump(cur, f, indent=1)
    except Exception:
        pass


with open(os.path.join(HERE, CFG["channels_file"]), encoding="utf-8") as f:
    CHANNELS = json.load(f)
GROUPS = CHANNELS["groups"]
if CFG["group"] not in GROUPS:
    CFG["group"] = CHANNELS.get("default", next(iter(GROUPS)))

LOG_PATH = os.path.join(HERE, "airband_log.csv")
CLIPS_DIR = os.path.join(HERE, "clips")


# ---------------------------------------------------------------- radio (receive only, RF A RX2)
class Radio:
    def __init__(self):
        import uhd
        self.uhd = uhd
        self.usrp = uhd.usrp.MultiUSRP("type=b200,num_recv_frames=4096")   # ~4 s of USB buffering at 2 MS/s
        self.usrp.set_rx_antenna("RX2", 0)                            # RF A, RX2 port
        for fn in ("set_rx_dc_offset", "set_rx_iq_balance"):
            try:
                getattr(self.usrp, fn)(True, 0)
            except Exception:
                pass
        try:
            self.usrp.set_rx_agc(False, 0)
        except Exception:
            pass
        st = uhd.usrp.StreamArgs("fc32", "sc16")
        st.channels = [0]
        self.rx = self.usrp.get_rx_stream(st)
        self.md = uhd.types.RXMetadata()
        self.overflows = 0
        self.dropped = 0
        self.q = queue.Queue(maxsize=40)                               # ~2 s of 50 ms chunks
        self.chunk = 0
        self._on = False
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        """Keep USB drained at all times; if the processing falls behind, drop chunks here (counted)
        instead of letting the B210 overflow."""
        while True:
            if not self._on or not self.chunk:
                time.sleep(0.01); continue
            buf = np.zeros((1, self.chunk), np.complex64)
            try:
                k = self.rx.recv(buf, self.md, 0.5)
            except Exception:
                time.sleep(0.05); continue
            if self.md.error_code == self.uhd.types.RXMetadataErrorCode.overflow:
                self.overflows += 1
            if k:
                try:
                    self.q.put_nowait(buf[0, :k])
                except queue.Full:
                    try:
                        self.q.get_nowait(); self.dropped += 1
                    except queue.Empty:
                        pass
                    self.q.put_nowait(buf[0, :k])

    def configure(self, fs, centre, gain):
        self.usrp.set_rx_rate(fs, 0)
        self.usrp.set_rx_bandwidth(min(56e6, fs), 0)
        self.usrp.set_rx_freq(self.uhd.types.TuneRequest(centre), 0)
        self.usrp.set_rx_gain(gain, 0)
        return self.usrp.get_rx_rate(0)

    def set_gain(self, g):
        self.usrp.set_rx_gain(g, 0)

    def stream(self, on, chunk=0):
        self._on = False
        time.sleep(0.05)
        mode = self.uhd.types.StreamMode.start_cont if on else self.uhd.types.StreamMode.stop_cont
        cmd = self.uhd.types.StreamCMD(mode)
        cmd.stream_now = True
        self.rx.issue_stream_cmd(cmd)
        while not self.q.empty():
            self.q.get_nowait()
        if on:
            self.chunk, self._on = int(chunk), True

    def read(self, n):
        return self.q.get(timeout=1.0)


# ---------------------------------------------------------------- simulated band
class SimBand:
    """Noise plus random AM transmissions on the group's channels (and an optional real recording)."""

    def __init__(self, fs, centre, chans, wav=None, seed=1):
        self.fs, self.centre, self.chans = fs, centre, chans
        self.rng = np.random.default_rng(seed)
        self.t = 0.0
        self.active = []                                    # [channel index, audio, pos, amp]
        self.next_t = 0.5
        self.wav = None
        if wav:
            try:
                from scipy.io import wavfile
                from scipy import signal as sg
                r, a = wavfile.read(wav)
                a = a.astype(np.float32)
                a = a.mean(axis=1) if a.ndim > 1 else a
                a = sg.resample_poly(a, dsp.AUDIO_FS, r)
                self.wav = (a / (np.abs(a).max() + 1e-9)).astype(np.float32)
            except Exception as ex:
                print("could not read", wav, ex)
        self.atis = [i for i, c in enumerate(chans) if c.get("atis")]

    def read(self, n):
        dt = n / self.fs
        x = (self.rng.standard_normal(n) + 1j * self.rng.standard_normal(n)).astype(np.complex64) * 3e-3
        if self.t >= self.next_t:
            i = int(self.rng.integers(len(self.chans)))
            if self.wav is not None:                      # replay the real recording only
                a = self.wav
            else:
                a = dsp.speechlike(float(self.rng.uniform(1.5, 5.0)), rng=self.rng)
            self.active.append([i, a, 0, float(10 ** self.rng.uniform(-2.0, -0.7))])
            self.next_t = self.t + float(self.rng.uniform(2.0, 6.0))
        for i in self.atis:                                 # ATIS: continuous broadcast
            if not any(a[0] == i for a in self.active):
                self.active.append([i, dsp.speechlike(30.0, rng=self.rng), 0, 0.02])
        keep = []
        for a in self.active:
            i, aud, pos, amp = a
            m = int(dt * dsp.AUDIO_FS) + 2
            seg = aud[pos:pos + m]
            if len(seg) < 2:
                continue
            off = self.chans[i]["f"] * 1e6 - self.centre
            y = dsp.am_modulate(seg, self.fs, off, amp=amp, t0=self.t)[:n]
            x[:len(y)] += y
            a[2] = pos + m - 2
            keep.append(a)
        self.active = keep
        self.t += dt
        return x


# ---------------------------------------------------------------- receiver engine (threads)
class Engine:
    CHUNK_S = 0.05

    def __init__(self):
        self.radio = None if SIM else Radio()
        self.stt = stt.Transcriber(CFG["stt_model"], CFG["language"], fake=SIM and not ARGS.wav)   # --wav: real Whisper
        self.lock = threading.Lock()
        self.running, self.paused = True, False
        self.audio_q = collections.deque(maxlen=400)
        self.listen = set()                                  # channel indices to play; empty = all
        self.monitor = False                                 # open squelch: hear the channel even with no signal
        self.transcripts = collections.deque(maxlen=200)
        self.wf = None
        self.n_seg = 0
        self.last_atis = {}
        self._gen = 0
        self.setup(CFG["group"])
        self.audio_ok = self._start_audio() if (CFG["audio"] and not SELFTEST) else False
        if not SELFTEST:
            threading.Thread(target=self._dsp_loop, daemon=True).start()

    # -- configuration
    def setup(self, group):
        with self.lock:
            self._gen += 1
            self.group = group
            self.chans = GROUPS[group]
            self.fs, self.centre = dsp.plan([c["f"] for c in self.chans])
            if self.radio:
                self.radio.stream(False)
                self.fs = self.radio.configure(self.fs, self.centre, CFG["rx_gain"])
                self.radio.stream(True, self.fs * Engine.CHUNK_S)
                self.src = self.radio
            else:
                self.src = SimBand(self.fs, self.centre, self.chans, ARGS.wav)
            self.chz = dsp.Channelizer(self.fs, self.centre, [c["f"] * 1e6 for c in self.chans])
            self.am = [dsp.AMChannel(self.chz.fs_ch, c["name"], c["f"] * 1e6, CFG["squelch_db"],
                                     max_s=25.0) for c in self.chans]
            self.listen = set()
            # one channel, or an ATIS test group: hear it continuously (antenna check)
            self.monitor = len(self.chans) == 1 or group.startswith("ATIS test")
            self.wf = None
            self.t0 = time.time()

    def set_squelch(self, v):
        CFG["squelch_db"] = float(v)
        for a in self.am:
            a.squelch_db = float(v)

    def set_gain(self, g):
        CFG["rx_gain"] = float(g)
        if self.radio:
            self.radio.set_gain(g)

    # -- audio out
    def _start_audio(self):
        """Playback with a jitter buffer: the radio delivers audio in bursts, so playback starts only once
        0.4 s is queued and re-buffers (instead of inserting tiny gaps) if it ever runs dry."""
        try:
            import sounddevice as sd
        except Exception:
            return False
        self._abuf = np.zeros(0, np.float32)
        self._playing = False
        self.underruns = 0
        lead = int(0.4 * dsp.AUDIO_FS)

        def cb(out, frames, t, status):
            while self.audio_q:
                self._abuf = np.concatenate([self._abuf, self.audio_q.popleft()])
            if len(self._abuf) > 2 * dsp.AUDIO_FS:                       # keep latency bounded (< 2 s)
                self._abuf = self._abuf[-lead:]
            if not self._playing and len(self._abuf) >= lead:
                self._playing = True
            if not self._playing or len(self._abuf) < frames:
                if self._playing:
                    self.underruns += 1
                self._playing = False
                out[:, 0] = 0
                return
            out[:, 0] = self._abuf[:frames]
            self._abuf = self._abuf[frames:]
        try:
            self._ast = sd.OutputStream(samplerate=dsp.AUDIO_FS, channels=1, dtype="float32", callback=cb,
                                        blocksize=1024, latency="high")
            self._ast.start()
            return True
        except Exception:
            return False

    # -- the processing loop
    def _dsp_loop(self):
        while self.running:
            if self.paused:
                time.sleep(0.05); continue
            with self.lock:
                gen, src, fs = self._gen, self.src, self.fs
            n = int(fs * self.CHUNK_S)
            t_read = time.time()
            try:
                x = src.read(n)
            except Exception as ex:
                print("read error:", repr(ex)); time.sleep(0.2); continue
            if SIM and not SELFTEST:
                time.sleep(max(0.0, self.CHUNK_S - (time.time() - t_read)))
            self.process(x, gen)

    def process(self, x, gen=None):
        with self.lock:
            if gen is not None and gen != self._gen:
                return
            now = (self.src.t if SIM else time.time())
            outs = self.chz.push(x)
            csnr = self.chz.take_snr()
            mix = None
            for i, (a, y) in enumerate(zip(self.am, outs)):
                aud, segs = a.process(y, now, csnr[i])
                if (a.open or self.monitor) and (not self.listen or i in self.listen):
                    mix = aud if mix is None or len(mix) != len(aud) else mix + aud
                for s in segs:
                    s["ch"] = i
                    s["wall"] = time.time() if not SIM else self.t0 + s["t0"]
                    if self.chans[i].get("atis"):
                        if time.time() - self.last_atis.get(i, 0) < 300:
                            continue
                        self.last_atis[i] = time.time()
                    self.n_seg += 1
                    if CFG.get("save_audio") and not SIM:
                        self._save_clip(s)
                    self.stt.submit(s)
            if self.audio_ok and outs and len(outs[0]):
                n16 = len(aud) if aud is not None else 0
                if mix is None and n16:
                    mix = np.zeros(n16, np.float32)                 # silence keeps playback steady
                if mix is not None:
                    self.audio_q.append(np.clip(mix, -1, 1).astype(np.float32))
            sp = self.chz.display_spectrum(512)
            if sp is not None:
                if self.wf is None:
                    self.wf = np.full((150, len(sp)), sp.min())
                self.wf = np.roll(self.wf, 1, axis=0); self.wf[0] = sp
                self.spec = sp
        while not self.stt.out.empty():
            r = self.stt.out.get()
            self.transcripts.appendleft(r)
            self._log(r)

    def _save_clip(self, s):
        try:
            from scipy.io import wavfile
            os.makedirs(CLIPS_DIR, exist_ok=True)
            fn = time.strftime("%Y%m%d_%H%M%S", time.localtime(s["wall"])) + f"_{s['freq'] / 1e6:.3f}.wav"
            wavfile.write(os.path.join(CLIPS_DIR, fn), dsp.AUDIO_FS, (s["audio"] * 32767).astype(np.int16))
        except Exception:
            pass

    def _log(self, r):
        if SIM:
            return
        try:
            new = not os.path.exists(LOG_PATH)
            with open(LOG_PATH, "a", encoding="utf-8") as f:
                if new:
                    f.write("time,freq_mhz,channel,duration_s,snr_db,who,callsign,items,text\n")
                inf = r.get("info", {})
                items = "; ".join(f"{k}={v}" for k, v in inf.items() if k not in ("callsign", "who"))
                q = lambda s: '"' + str(s).replace('"', "'") + '"'
                f.write(",".join([time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r["wall"])),
                                  f"{r['freq'] / 1e6:.3f}", q(r["name"]), f"{r['dur']:.1f}", f"{r['snr']:.0f}",
                                  q(inf.get("who", "")), q(inf.get("callsign", "")), q(items),
                                  q(("(unsure) " if r["text"] and r.get("conf", 1) < 0.45 else "") + r["text"])]) + "\n")
        except Exception:
            pass

    def stop(self):
        self.running = False
        self.stt.stop()
        if self.radio:
            try:
                self.radio.stream(False)
            except Exception:
                pass


# ---------------------------------------------------------------- GUI (same dark instrument look as the BT suite)
FIG_BG, PANEL, PANEL_E = "#04070c", "#0a1119", "#1c2d3f"
INK, SUBINK = "#dbe7f3", "#8097ad"
HEAD_BG, ACCENT, ACCENT2, LOGO = "#071320", "#1fb6ff", "#ffb027", "#7fe3ff"
ON_C, IDLE_C, ALERT_C, GRID = "#1ed47f", "#51627a", "#ff5c5c", "#13202c"

plt.rcParams.update({"figure.facecolor": FIG_BG, "savefig.facecolor": FIG_BG, "text.color": INK,
                     "axes.edgecolor": PANEL_E, "font.size": 9})
fig = plt.figure(figsize=(15, 8.2))
fig.canvas.manager.set_window_title("B210 Airband Listener" + (" - SIMULATION" if SIM else ""))

eng = Engine()


def dark(ax):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=SUBINK, labelsize=7.5)
    for s in ax.spines.values():
        s.set_color(PANEL_E)


# header
axh = fig.add_axes([0, 0.945, 1, 0.055]); axh.axis("off"); axh.set_xlim(0, 100); axh.set_ylim(0, 1)
axh.add_patch(Rectangle((0, 0), 100, 1, fc=HEAD_BG, ec="none"))
axh.add_patch(Rectangle((0, 0), 100, 0.04, fc=ACCENT, ec="none"))
axh.text(1.1, 0.62, "B210", color=LOGO, fontsize=16, weight="bold", va="center")
axh.text(6.2, 0.64, "Airband Listener", color="white", fontsize=14, weight="bold", va="center")
axh.text(6.2, 0.24, "VHF 118-137 MHz AM  ·  RF A RX2  ·  receive only  ·  "
         + ("SIMULATION - simulated signals and transcripts" if SIM else "live"), color=ACCENT, fontsize=8.5,
         va="center")
hdr_status = axh.text(98.5, 0.5, "", color=INK, fontsize=8.5, va="center", ha="right", family="monospace")

# spectrum + waterfall
ax_sp = fig.add_axes([0.045, 0.67, 0.55, 0.245]); dark(ax_sp)
ax_wf = fig.add_axes([0.045, 0.415, 0.55, 0.215]); dark(ax_wf)
# channel activity
ax_ch = fig.add_axes([0.045, 0.06, 0.33, 0.30]); dark(ax_ch)
# transcripts
ax_tx = fig.add_axes([0.615, 0.06, 0.37, 0.855]); dark(ax_tx); ax_tx.set_xticks([]); ax_tx.set_yticks([])

# controls
fig.text(0.39, 0.345, "CHANNEL GROUP", color=SUBINK, fontsize=7.5, weight="bold")
ax_grp = fig.add_axes([0.39, 0.175, 0.205, 0.165]); ax_grp.set_facecolor(PANEL)
names = list(GROUPS)
r_grp = RadioButtons(ax_grp, names, active=names.index(CFG["group"]), activecolor=ACCENT)
for lb in r_grp.labels:
    lb.set_color(INK); lb.set_fontsize(7.8)
for s in ax_grp.spines.values():
    s.set_color(PANEL_E)
ax_g = fig.add_axes([0.43, 0.135, 0.14, 0.022]); s_gain = Slider(ax_g, "RX gain", 0, 76, valinit=CFG["rx_gain"], valstep=1)
ax_q = fig.add_axes([0.43, 0.10, 0.14, 0.022]); s_sq = Slider(ax_q, "Squelch dB", 3, 25, valinit=CFG["squelch_db"], valstep=0.5)
for s in (s_gain, s_sq):
    s.label.set_color(INK); s.label.set_fontsize(7.5); s.valtext.set_color(INK); s.valtext.set_fontsize(7.5)
    s.poly.set_color(ACCENT); s.ax.set_facecolor(PANEL_E)
ax_p = fig.add_axes([0.39, 0.055, 0.047, 0.032]); b_pause = Button(ax_p, "Pause")
ax_c = fig.add_axes([0.4405, 0.055, 0.047, 0.032]); b_clear = Button(ax_c, "Clear")
ax_l = fig.add_axes([0.491, 0.055, 0.05, 0.032]); b_all = Button(ax_l, "Hear all")
ax_m = fig.add_axes([0.545, 0.055, 0.05, 0.032]); b_mon = Button(ax_m, "Open sq.")
for b in (b_pause, b_clear, b_all, b_mon):
    b.ax.set_facecolor("#101d2a"); b.color, b.hovercolor = "#101d2a", "#15344a"; b.label.set_color(INK)
    b.label.set_fontsize(8)


def on_group(lbl):
    CFG["group"] = lbl; save_cfg()
    eng.setup(lbl)


r_grp.on_clicked(on_group)
s_gain.on_changed(lambda v: (eng.set_gain(v), save_cfg()))
s_sq.on_changed(lambda v: (eng.set_squelch(v), save_cfg()))


def on_pause(_):
    eng.paused = not eng.paused
    b_pause.label.set_text("Resume" if eng.paused else "Pause")


b_pause.on_clicked(on_pause)
b_clear.on_clicked(lambda e: eng.transcripts.clear())
b_all.on_clicked(lambda e: eng.listen.clear())


def on_monitor(_):
    eng.monitor = not eng.monitor


b_mon.on_clicked(on_monitor)


def on_click(ev):
    """Click a channel row to listen to it alone (click again to add/remove); 'Hear all' resets."""
    if ev.inaxes is not ax_ch or ev.ydata is None:
        return
    i = int(round(ev.ydata))
    if 0 <= i < len(eng.chans):
        eng.listen ^= {i}


fig.canvas.mpl_connect("button_press_event", on_click)


def draw():
    with eng.lock:
        chans, am, fs, centre = list(eng.chans), list(eng.am), eng.fs, eng.centre
        sp = getattr(eng, "spec", None)
        wf = None if eng.wf is None else eng.wf.copy()
        listen = set(eng.listen)
    f_mhz = (centre + np.linspace(-fs / 2, fs / 2, 512, endpoint=False)) / 1e6
    # spectrum
    ax_sp.clear(); dark(ax_sp)
    if sp is not None:
        ax_sp.plot(f_mhz, sp, color=ACCENT, lw=0.9)
        lo, hi = np.percentile(sp, 5) - 5, max(sp.max() + 5, np.percentile(sp, 5) + 30)
        ax_sp.set_ylim(lo, hi)
        for c, a in zip(chans, am):
            col = ON_C if a.open else "#3b5a78"
            ax_sp.axvline(c["f"], color=col, lw=1.6 if a.open else 0.7, alpha=0.9)
            ax_sp.text(c["f"], hi - 1, f" {c['f']:.3f}\n {c['name']}", color=col, fontsize=6.3, rotation=90,
                       va="top", ha="center")
    ax_sp.set_xlim(f_mhz[0], f_mhz[-1])
    ax_sp.grid(color=GRID, lw=0.6)
    ax_sp.set_ylabel("dB (rel.)", color=SUBINK, fontsize=7.5)
    ax_sp.set_title(f"Spectrum  {f_mhz[0]:.2f} - {f_mhz[-1]:.2f} MHz   ({fs / 1e6:g} MS/s, every channel at once)",
                    color=LOGO, fontsize=9, loc="left", weight="bold")
    # waterfall
    ax_wf.clear(); dark(ax_wf)
    if wf is not None:
        v0 = np.percentile(wf, 5)
        ax_wf.imshow(wf, aspect="auto", cmap="viridis", vmin=v0, vmax=v0 + 35, origin="upper",
                     extent=[f_mhz[0], f_mhz[-1], wf.shape[0] * Engine.CHUNK_S, 0], interpolation="nearest")
    ax_wf.set_xlabel("frequency (MHz)", color=SUBINK, fontsize=7.5)
    ax_wf.set_ylabel("seconds ago", color=SUBINK, fontsize=7.5)
    # channels
    ax_ch.clear(); dark(ax_ch)
    n = len(chans)
    for i, (c, a) in enumerate(zip(chans, am)):
        col = ON_C if a.open else IDLE_C
        ax_ch.barh(i, max(0.0, min(a.snr_db, 40)), height=0.62, color=col, alpha=0.85)
        mark = "♪" if (not listen or i in listen) else " "
        if eng.monitor and (not listen or i in listen):
            mark = "♫"
        ax_ch.text(-29, i, f"{mark} {c['f']:.3f} {c['name'][:18]}", color=INK if a.open else SUBINK,
                   fontsize=7.4, va="center", ha="left", family="monospace")
        if a.open:
            ax_ch.text(min(a.snr_db, 40) + 0.6, i, "ON AIR", color=ON_C, fontsize=7, va="center", weight="bold")
    ax_ch.axvline(CFG["squelch_db"], color=ACCENT2, lw=1, ls="--")
    ax_ch.axvline(0, color=PANEL_E, lw=0.8)
    ax_ch.set_xlim(-30, 45); ax_ch.set_ylim(n - 0.5, -0.5); ax_ch.set_yticks([])
    ax_ch.set_xticks([0, 10, 20, 30, 40])
    ax_ch.set_xlabel("signal above channel noise (dB)   - - squelch      click a row = listen", color=SUBINK,
                     fontsize=7)
    ax_ch.set_title("Channels", color=LOGO, fontsize=9, loc="left", weight="bold")
    # transcripts
    ax_tx.clear(); dark(ax_tx); ax_tx.set_xticks([]); ax_tx.set_yticks([]); ax_tx.set_xlim(0, 1); ax_tx.set_ylim(0, 1)
    ax_tx.set_title("What they say  (newest first)", color=LOGO, fontsize=9, loc="left", weight="bold")
    y = 0.985
    items = list(eng.transcripts)
    if not items:
        ax_tx.text(0.03, 0.95, "Waiting for transmissions...\n\n" + eng.stt.state, color=SUBINK, fontsize=8.5,
                   va="top", family="monospace")
    for r in items:
        if y < 0.04:
            break
        inf = r.get("info", {})
        when = time.strftime("%H:%M:%S", time.localtime(r["wall"]))
        who = inf.get("who", "")
        alert = inf.get("alert")
        head = f"{when}  {r['freq'] / 1e6:.3f}  {r['name'][:16]:<16} {who:<6} {r['dur']:4.1f}s"
        ax_tx.text(0.02, y, head, color=ALERT_C if alert else ACCENT, fontsize=7.4, va="top", family="monospace",
                   weight="bold")
        y -= 0.026
        keys = "  ".join(f"{k} {v}" for k, v in inf.items() if k not in ("who",))
        if keys:
            ax_tx.text(0.04, y, keys[:70], color=ACCENT2, fontsize=7.4, va="top", family="monospace")
            y -= 0.024
        unsure = bool(r["text"]) and r.get("conf", 1.0) < 0.45      # Whisper's own confidence is low
        txt = ("(unsure) " if unsure else "") + r["text"] if r["text"] else "(no speech recognised)"
        for line in textwrap.wrap(txt, 66)[:3]:
            ax_tx.text(0.04, y, line, color=INK if (r["text"] and not unsure) else SUBINK, fontsize=7.6, va="top",
                       style="italic" if unsure else "normal")
            y -= 0.024
        y -= 0.012
    # header status
    ovf = eng.radio.overflows if eng.radio else 0
    drp = eng.radio.dropped if eng.radio else 0
    b_mon.label.set_text("Squelch on" if eng.monitor else "Open sq.")
    b_mon.ax.set_facecolor(ACCENT2 if eng.monitor else "#101d2a")
    hdr_status.set_text(f"{eng.group}  ·  clips {eng.n_seg}  ·  to transcribe {eng.stt.backlog()}"
                        f"{' (working)' if eng.stt.busy else ''}  ·  {eng.stt.state[:44]}"
                        + (f"  ·  overflows {ovf}" if ovf else "")
                        + (f"  ·  PC too slow, dropped {drp}: use a smaller group" if drp else "")
                        + ("" if eng.audio_ok or SELFTEST else "  ·  audio off"))


if SELFTEST:
    for _ in range(int(40 / Engine.CHUNK_S)):                      # 40 s of simulated band, as fast as possible
        eng.process(eng.src.read(int(eng.fs * Engine.CHUNK_S)))
    while eng.stt.backlog() or eng.stt.busy:
        time.sleep(0.1)
    time.sleep(0.3)
    eng.process(eng.src.read(int(eng.fs * Engine.CHUNK_S)))
    draw()
    out = os.path.join(HERE, "selftest_airband.png")
    fig.savefig(out, dpi=92)
    print("clips", eng.n_seg, "transcripts", len(eng.transcripts))
    for r in list(eng.transcripts)[:6]:
        print(f"  {r['freq'] / 1e6:.3f} {r['name']:<20} {r['dur']:.1f}s  {r['info']}  {r['text'][:60]}")
    print("wrote", out)
    sys.exit(0)

plt.ion(); plt.show()
try:
    fig.canvas.manager.window.showMaximized()
except Exception:
    pass
while plt.fignum_exists(fig.number):
    try:
        draw()
    except Exception as ex:
        print("draw error:", repr(ex))
    fig.canvas.draw_idle()
    plt.pause(0.5)                    # redraw twice a second: leaves the CPU to the radio
eng.stop()

"""
Airband DSP: one wideband capture -> many AM voice channels at once.

  wideband IQ (fs, e.g. 5 MS/s)                      one FFT per block (overlap-save)
      |                                                 |
      +--> channelizer: for every channel, take the FFT bins around it (+/- 4 kHz, smooth edges),
      |    small inverse FFT -> complex baseband at ~25-50 kHz
      +--> AM demodulator: envelope, carrier level, audio = envelope/carrier - 1, 300-3400 Hz
      +--> squelch: carrier power vs the channel's own noise floor (open above +N dB, 0.5 s hang)
      +--> segmenter: one transmission = one audio clip (16 kHz) for speech-to-text

Pure numpy/scipy, no radio code: the same functions run on live samples and in simulation.
"""
import numpy as np
from scipy import signal
try:
    from scipy import fft as _fft
    _FFT = lambda x: _fft.fft(x, workers=-1)
    _IFFT = lambda x: _fft.ifft(x, workers=-1)
except Exception:                                   # pragma: no cover
    _FFT, _IFFT = np.fft.fft, np.fft.ifft

AUDIO_FS = 16000                    # speech-to-text and playback rate
RATES = (2e6, 4e6, 5e6, 8e6, 10e6, 12.5e6, 16e6, 20e6)   # receiver rates the B210 handles well
CH_FS = 32000                       # every channel comes out at exactly 32 kHz (then /2 -> 16 kHz)
CH_M = 2048                         # small inverse FFT per channel
PASS_HZ, STOP_HZ = 3400.0, 5200.0   # AM voice: +/-3.4 kHz flat, gone by +/-5.2 kHz (8.33 kHz spacing safe)


def plan(freqs_mhz, margin_hz=0.6e6, dc_guard_hz=60e3):
    """Pick the receiver rate and centre so every channel is inside the band and none sits on the
    receiver's own DC (LO leakage) spike. Returns (fs, centre_hz)."""
    f = np.asarray(freqs_mhz, float) * 1e6
    lo, hi = f.min(), f.max()
    span = hi - lo + 2 * margin_hz
    fs = next((r for r in RATES if r >= span), RATES[-1])
    c = (lo + hi) / 2
    for step in (0, 150e3, -150e3, 300e3, -300e3, 450e3, -450e3):
        if np.all(np.abs(f - (c + step)) > dc_guard_hz):
            c = c + step
            break
    return fs, round(c / 1e3) * 1e3


class Channelizer:
    """Overlap-save FFT channelizer: one big FFT per block, one small IFFT per channel.
    AM detection uses only the envelope, so the per-block phase steps of bin selection don't matter."""

    def __init__(self, fs, centre_hz, freqs_hz):
        # block size chosen so the channel rate is exactly 32 kHz: N = M * fs / 32 kHz
        # (2 MS/s -> 128 000, 5 MS/s -> 320 000, 20 MS/s -> 1 280 000; all fast sizes for the FFT)
        self.fs = float(fs)
        self.m = CH_M
        self.n = int(round(self.m * self.fs / CH_FS))
        self.overlap = self.n // 4
        self.step = self.n - self.overlap
        self.fs_ch = self.fs * self.m / self.n
        self.offsets = np.asarray(freqs_hz, float) - centre_hz
        df = self.fs / self.n
        k = (np.fft.fftfreq(self.m) * self.m).astype(int)          # bins around each channel, IFFT order
        fk = np.abs(k) * df
        taper = np.where(fk <= PASS_HZ, 1.0,
                         np.where(fk >= STOP_HZ, 0.0, 0.5 * (1 + np.cos(np.pi * (fk - PASS_HZ) / (STOP_HZ - PASS_HZ)))))
        self.taper = taper
        self.k = k
        self.k0 = np.round(self.offsets / df).astype(int)
        self.buf = np.zeros(0, np.complex64)
        # zero-phase filter -> circular wrap at both block edges: drop overlap/2 at each end
        self.h = (self.overlap // 2) * self.m // self.n
        self.spec = None                                             # last block's power spectrum (for display)
        # carrier detector (as in the earlier working receiver): strongest 15.6 Hz bin within +/-3 kHz of the
        # channel (AM puts much of its power into one steady carrier) versus the median of the empty
        # spectrum 10-40 kHz either side. Far more sensitive than the power of the whole channel.
        df = self.fs / self.n
        kc = np.arange(-int(3000 / df), int(3000 / df) + 1)
        kr = np.arange(int(10e3 / df), int(40e3 / df))
        self.kc, self.kr = kc, np.concatenate([-kr[::-1], kr])
        self.snr_bias = 10 * np.log10(np.log(len(kc)) + 0.58) + 1.6   # noise-only level of the statistic
        self.snrs = [[] for _ in self.offsets]

    def push(self, x):
        """Feed wideband samples; returns a list of per-channel complex basebands (may be empty arrays)."""
        self.buf = np.concatenate([self.buf, np.asarray(x, np.complex64)])
        outs = [[] for _ in self.offsets]
        while len(self.buf) >= self.n:
            blk = self.buf[:self.n]
            X = _FFT(blk)
            self.spec = np.abs(X) ** 2
            P = self.spec
            for i, k0 in enumerate(self.k0):
                y = _IFFT(X[(k0 + self.k) % self.n] * self.taper * (self.m / self.n))
                outs[i].append(y[self.h:self.m - self.h].astype(np.complex64))
                pc = P[(k0 + self.kc) % self.n]
                pc = np.convolve(pc, np.ones(3), "same") / 3              # carrier may straddle two bins
                pr = np.median(P[(k0 + self.kr) % self.n])
                j = int(np.argmax(pc))
                self.snrs[i].append((float(10 * np.log10(pc[j] / (pr + 1e-30) + 1e-30) - self.snr_bias),
                                    float(self.kc[j] * self.fs / self.n)))
            self.buf = self.buf[self.step:]
        return [np.concatenate(o) if o else np.zeros(0, np.complex64) for o in outs]

    def take_snr(self):
        """(carrier SNR dB, carrier offset Hz) per channel since the last call (strongest block), or None."""
        out = [max(v) if v else None for v in self.snrs]
        self.snrs = [[] for _ in self.offsets]
        return out

    def display_spectrum(self, bins=1024):
        """Power spectrum of the last block in dB, decimated to `bins` points, centred (for the GUI)."""
        if self.spec is None:
            return None
        s = np.fft.fftshift(self.spec).reshape(bins, -1).mean(axis=1)
        return 10 * np.log10(s / (self.n ** 2) + 1e-20)


class NoiseReducer:
    """Streaming spectral noise reduction for voice (16 kHz): 32 ms frames, 50 % overlap, sqrt-Hann.
    The hiss is learnt per frequency bin as a slowly rising running minimum of the smoothed spectrum
    (so speech doesn't count as noise), and each bin is attenuated by a Wiener-like gain with a floor
    (so the result keeps a little natural noise and no 'musical' artefacts)."""

    def __init__(self, n=512, strength=1.6, floor=0.18):
        self.n, self.h = n, n // 2
        self.win = np.sqrt(np.hanning(n + 1)[:n])
        self.strength, self.floor = strength, floor
        self.inbuf = np.zeros(0, np.float32)
        self.ola = np.zeros(n)
        self.psd = None
        self.noise = None
        self.g_prev = np.ones(n // 2 + 1)

    def process(self, x):
        self.inbuf = np.concatenate([self.inbuf, x])
        out = []
        while len(self.inbuf) >= self.n:
            fr = self.inbuf[:self.n] * self.win
            X = np.fft.rfft(fr)
            p = np.abs(X) ** 2
            self.psd = p if self.psd is None else 0.7 * self.psd + 0.3 * p
            if self.noise is None:
                self.noise = self.psd.copy()
            self.noise = np.minimum(self.noise * 1.004, self.psd)       # rises ~3 dB/s, falls at once
            snr = self.psd / (self.noise * 1.8 + 1e-12)
            g = np.maximum(1 - self.strength / (snr + 1e-9), self.floor)
            g = 0.6 * g + 0.4 * self.g_prev                              # smooth in time
            self.g_prev = g
            y = np.fft.irfft(X * g, self.n) * self.win
            self.ola += y
            out.append(self.ola[:self.h].copy())
            self.ola = np.concatenate([self.ola[self.h:], np.zeros(self.h)])
            self.inbuf = self.inbuf[self.h:]
        return np.concatenate(out).astype(np.float32) if out else np.zeros(0, np.float32)


class AMChannel:
    """AM demodulator + squelch + transmission segmenter for one channel."""

    def __init__(self, fs_ch, name="", freq_hz=0.0, squelch_db=8.0, hang_s=1.5, min_s=0.6, max_s=25.0):
        self.fs, self.name, self.freq = float(fs_ch), name, freq_hz
        self.squelch_db, self.hang, self.min_s, self.max_s = squelch_db, hang_s, min_s, max_s
        assert abs(self.fs - 2 * AUDIO_FS) < 1, "channelizer must deliver 32 kHz"
        self.dec = signal.firwin(63, 6500, fs=self.fs)                 # 32 -> 16 kHz, continuous state
        self.zd = np.zeros(len(self.dec) - 1)
        self._odd = 0
        self.off, self.n0 = 0.0, 0                                     # carrier offset (Hz), sample counter
        self.nr = NoiseReducer()
        self.agc = 0.05                                                # audio level tracker (rms)
        self.lp = signal.butter(2, 40, fs=self.fs, output="sos")       # carrier reference: +/-40 Hz around it
        self.zl = np.zeros((self.lp.shape[0], 2), complex)
        self.bp = signal.butter(4, [300, 3400], btype="band", fs=AUDIO_FS, output="sos")
        self.zi = signal.sosfilt_zi(self.bp) * 0
        self.frame = max(1, int(self.fs * 0.02))                       # 20 ms squelch frames
        self.noise = None                                              # carrier-power noise floor
        self.snr_db = 0.0
        self.open = False
        self._hang_left = 0.0
        self._seg, self._seg_t0, self._pre = [], None, np.zeros(0, np.float32)
        self.carrier = 1e-6
        self.level = 0.0                                               # 0..1 for the activity bar

    def process(self, y, t_now, carrier_snr=None):
        """y: complex baseband at fs_ch. Returns (audio at 16 kHz for this chunk, finished clips)."""
        done = []
        if len(y) == 0:
            return None, done
        env = np.abs(y).astype(np.float64)
        p = env ** 2
        nf = len(p) // self.frame
        if nf:
            fr = p[:nf * self.frame].reshape(nf, self.frame).mean(axis=1)
            pmin = float(np.percentile(fr, 20))
            if self.noise is None:
                self.noise = pmin
            # floor follows quickly down, very slowly up, and never up while the channel is open
            # (otherwise a long transmission would raise its own noise floor)
            if pmin < self.noise:
                self.noise = pmin
            elif not self.open:
                self.noise = self.noise * 0.998 + pmin * 0.002
            self.snr_db = float(10 * np.log10(fr.max() / (self.noise + 1e-30)))
        if carrier_snr is not None:                                    # prefer the carrier detector
            csnr, coff = carrier_snr
            self.snr_db = max(self.snr_db, csnr)
            if csnr > self.squelch_db / 2:                             # follow the carrier's frequency offset
                self.off = coff if abs(coff - self.off) > 200 else 0.8 * self.off + 0.2 * coff
        # coherent AM detector: move the carrier to 0 Hz, extract it with a +/-40 Hz filter (the reference),
        # and project the signal onto it. Unlike the envelope, this stays intelligible below the noise.
        n = np.arange(self.n0, self.n0 + len(y))
        self.n0 = (self.n0 + len(y)) % int(self.fs * 1000)
        ys = y * np.exp(-2j * np.pi * self.off * n / self.fs)
        ref, self.zl = signal.sosfilt(self.lp, ys, zi=self.zl)
        c = float(np.mean(np.abs(ref)))
        k = 0.5 if c > self.carrier else 0.05
        self.carrier = (1 - k) * self.carrier + k * c if self.carrier > 1e-9 else c
        a = np.real(ys * np.conj(ref)) / (np.abs(ref) * self.carrier + 1e-12) - 1.0
        a, self.zd = signal.lfilter(self.dec, 1.0, a, zi=self.zd)
        a16 = a[self._odd::2]                                          # keep the 2:1 phase across chunks
        self._odd = (self._odd + len(a)) % 2
        a16, self.zi = signal.sosfilt(self.bp, a16, zi=self.zi)
        a16 = self.nr.process(a16.astype(np.float32))
        if len(a16):
            # automatic level: fast attack, slow release, then a soft limiter (no crackle on noise peaks)
            r = float(np.sqrt(np.mean(a16 ** 2)) + 1e-6)
            self.agc = r if r > self.agc else 0.97 * self.agc + 0.03 * r
            a16 = np.tanh(a16 * (0.2 / max(self.agc, 1e-3)) * 1.2) / 1.2
        a16 = a16.astype(np.float32)
        dur = len(y) / self.fs
        # squelch with hang time
        # hysteresis (as in the earlier working receiver): open above the threshold, stay open down to half
        is_on = self.snr_db > (self.squelch_db / 2 if self.open else self.squelch_db)
        if is_on:
            self._hang_left = self.hang
        else:
            self._hang_left -= dur
        was = self.open
        self.open = is_on or self._hang_left > 0
        self.level = float(np.clip((self.snr_db - 3) / 30, 0, 1))
        # segmenting
        if self.open and not was:
            self._seg, self._seg_t0 = [self._pre], t_now - len(self._pre) / AUDIO_FS - dur
        if self.open:
            self._seg.append(a16)
            if sum(len(s) for s in self._seg) / AUDIO_FS >= self.max_s:
                done.append(self._finish())
                self._seg, self._seg_t0 = [], t_now
        elif was:
            seg = self._finish()
            if seg is not None:
                done.append(seg)
        self._pre = a16[-int(0.25 * AUDIO_FS):]
        return a16, [d for d in done if d is not None]

    def _finish(self):
        if not self._seg:
            return None
        a = np.concatenate(self._seg)
        self._seg = []
        if len(a) / AUDIO_FS < self.min_s:
            return None
        pk = np.max(np.abs(a)) + 1e-9
        return dict(t0=self._seg_t0, audio=(a / pk * 0.9).astype(np.float32), name=self.name,
                    freq=self.freq, dur=len(a) / AUDIO_FS, snr=self.snr_db)


# ------------------------------------------------------------------ simulation helpers
def speechlike(dur, fs=AUDIO_FS, rng=None):
    """Voice-like test audio: a 110-160 Hz buzz through moving formants, chopped into syllables."""
    rng = rng or np.random.default_rng()
    n = int(dur * fs); t = np.arange(n) / fs
    f0 = 130 + 25 * np.sin(2 * np.pi * 0.7 * t)
    src = signal.sawtooth(2 * np.pi * np.cumsum(f0) / fs)
    out = np.zeros(n)
    for fc in (500, 1500, 2500):
        b = signal.butter(2, [fc * 0.8, fc * 1.2], btype="band", fs=fs, output="sos")
        out += signal.sosfilt(b, src) * (1.0 if fc == 500 else 0.5)
    syl = (np.sin(2 * np.pi * rng.uniform(3, 5) * t) > -0.3).astype(float)
    syl = signal.sosfilt(signal.butter(2, 30, fs=fs, output="sos"), syl)
    a = out * syl
    return (a / (np.max(np.abs(a)) + 1e-9)).astype(np.float32)


def am_modulate(audio16k, fs, offset_hz, amp=1.0, depth=0.8, t0=0.0):
    """AM signal at wideband rate fs, offset_hz from the receiver centre."""
    n = int(len(audio16k) * fs / AUDIO_FS)
    ti = np.arange(n) / fs
    a = np.interp(ti, np.arange(len(audio16k)) / AUDIO_FS, audio16k)
    return (amp * (1 + depth * a) * np.exp(2j * np.pi * offset_hz * (ti + t0))).astype(np.complex64)

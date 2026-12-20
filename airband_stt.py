"""
Speech-to-text for airband clips, and extraction of the key ATC items from the text.

Engine: faster-whisper (Whisper, run offline on the CPU with int8). The model downloads once on first
use (small ~ 0.5 GB) into the Hugging Face cache; after that nothing leaves the PC.
Any CTranslate2 Whisper model works, including ATC-fine-tuned ones: set "stt_model" in config.json.
"""
import re
import json
import threading
import queue
import time
import numpy as np

ATC_PROMPT = ("Air traffic control, Milano. Linate tower, Malpensa tower, Milano radar, ground, delivery. "
              "ITA Airways, Alitalia, easyJet, Ryanair, Wizz Air, Lufthansa, Speedbird, Swiss, Air France, "
              "KLM, Volotea, Neos, Aeroitalia, Air Dolomiti, DHL, Cargolux. Runway 35, runway 17, "
              "cleared to land, cleared for takeoff, line up and wait, hold short, taxi via, QNH 1013, "
              "squawk 7000, flight level 240, descend, climb, heading, knots, contact, wilco, roger.")

# junk Whisper invents on noise
def _words(t):
    return re.findall(r"[a-z0-9]+", t.lower())


_PROMPT_W = None


def echoes_prompt(text):
    """True if the text is mostly a copy of the vocabulary hint (Whisper repeats it when the audio is unclear)."""
    global _PROMPT_W
    if _PROMPT_W is None:
        _PROMPT_W = _words(ATC_PROMPT)
    w = _words(text)
    if len(w) < 3:
        return False
    best, P = 0, _PROMPT_W
    for i in range(len(w)):                     # longest run of words that also appears, in order, in the hint
        for j in range(len(P)):
            k = 0
            while i + k < len(w) and j + k < len(P) and w[i + k] == P[j + k]:
                k += 1
            best = max(best, k)
    common = sum(1 for x in w if x in set(P))
    return best >= 4 or (len(w) >= 4 and common / len(w) > 0.8)


_HALLUCINATIONS = re.compile(r"^(thank you|thanks for watching|you|bye|subtitles by.*|\.+|grazie.*)[.!]?$", re.I)


class Transcriber:
    """Clips in, transcripts out. Whisper runs in a separate process (airband_stt_worker.py), so its native
    libraries never share a process with UHD (on Windows they can clash: WinError 127)."""

    def __init__(self, model="small", language="it+en", device="cpu", compute_type="int8", fake=False):
        self.model_name, self.language, self.fake = model, (language or "it+en"), fake
        self.q, self.out = queue.Queue(maxsize=50), queue.Queue()
        self.state, self.busy, self.proc = "idle", False, None
        self._pending, self._next_id, self._lock = {}, 0, threading.Lock()
        if fake:
            self.state = "SIMULATED transcripts"
        else:
            self._start()
        threading.Thread(target=self._feed, daemon=True).start()

    def _start(self):
        import os, sys, subprocess
        worker = os.path.join(os.path.dirname(os.path.abspath(__file__)), "airband_stt_worker.py")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            self.proc = subprocess.Popen([sys.executable, worker, self.model_name, self.language, ATC_PROMPT],
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, creationflags=flags)
            threading.Thread(target=self._read, daemon=True).start()
        except Exception as ex:
            self.state = f"speech-to-text OFF: cannot start worker ({ex})"

    def submit(self, seg):
        try:
            self.q.put_nowait(seg)
        except queue.Full:
            self.state = "backlog full - dropping clips"

    def backlog(self):
        return self.q.qsize() + len(self._pending)

    def stop(self):
        if self.proc:
            try:
                self.proc.kill()
            except Exception:
                pass

    def _feed(self):
        while True:
            seg = self.q.get()
            if self.fake or self.proc is None or self.proc.poll() is not None or "OFF" in self.state:
                self._done(seg, _fake_text(seg) if self.fake else "", 1.0 if self.fake else 0.0)
                continue
            with self._lock:
                i = self._next_id; self._next_id += 1
                self._pending[i] = seg
            a = np.ascontiguousarray(seg["audio"], np.float32)
            try:
                self.proc.stdin.write((json.dumps({"id": i, "len": len(a)}) + "\n").encode())
                self.proc.stdin.write(a.tobytes()); self.proc.stdin.flush()
                self.busy = True
            except Exception:
                with self._lock:
                    self._pending.pop(i, None)
                self._done(seg, "", 0.0)

    def _read(self):
        for line in self.proc.stdout:
            try:
                msg = json.loads(line)
            except Exception:
                continue
            if "state" in msg:
                self.state = msg["state"]
                continue
            with self._lock:
                seg = self._pending.pop(msg.get("id"), None)
                self.busy = bool(self._pending)
            if seg is not None:
                text, conf = msg.get("text", ""), msg.get("conf", 0.0)
                if _HALLUCINATIONS.match(text) or echoes_prompt(text):
                    text, conf = "", 0.0                 # Whisper guessed from its hint: not real speech
                seg = dict(seg); seg["lang"] = msg.get("lang", "")
                self._done(seg, text, conf)
        if "OFF" not in self.state:
            self.state = "speech-to-text OFF: worker stopped (see airband_stt_error.log)"

    def _done(self, seg, text, conf):
        seg = dict(seg); seg.pop("audio", None)
        seg.update(text=text, conf=conf, info=extract(text.replace("[SIM] ", "")), t_done=time.time())
        self.out.put(seg)


_FAKE = ["ITA 2 Papa Mike, Linate tower, runway 35, wind 340 degrees 6 knots, cleared to land",
         "Cleared to land runway 35, ITA 2 Papa Mike",
         "easy 41 Charlie, descend flight level 110, contact Milano radar 126.75",
         "Ryanair 8 Lima Golf, line up and wait runway 35",
         "Linate ground, Speedbird 576, stand 12, request taxi, information Kilo, QNH 1018",
         "Lufthansa 1 Alpha Bravo, squawk 4521, climb flight level 240, turn right heading 270",
         "Wizz 3 Tango, hold short runway 35, traffic on final",
         "India Alpha Bravo Charlie Delta, Linate tower, report downwind, QNH 1017"]


def _fake_text(seg):
    return "[SIM] " + _FAKE[int(seg.get("t0", 0) * 7) % len(_FAKE)]


# ------------------------------------------------------------------ text -> key ATC items
_NUM = {"zero": "0", "one": "1", "two": "2", "three": "3", "tree": "3", "four": "4", "fower": "4",
        "five": "5", "fife": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "niner": "9",
        "uno": "1", "due": "2", "tre": "3", "quattro": "4", "cinque": "5", "sei": "6", "sette": "7",
        "otto": "8", "nove": "9", "zero": "0"}
_ALPHA = ["alpha", "alfa", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet",
          "juliett", "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo", "sierra", "tango",
          "uniform", "victor", "whiskey", "xray", "x-ray", "yankee", "zulu"]
_AIRLINES = ["ita", "alitalia", "easy", "easyjet", "ryanair", "wizz", "speedbird", "lufthansa", "swiss",
             "air france", "airfrans", "klm", "volotea", "neos", "aeroitalia", "dolomiti", "dhl", "cargolux",
             "vueling", "iberia", "transavia", "air dolomiti", "emirates", "qatari", "turkish", "aegean", "norshuttle",
             "brussels", "austrian", "tap", "air europa", "luxair", "finnair", "scandinavian", "eurowings"]


def normalise(text):
    """'one two tree' -> '123', 'papa mike' -> 'PM', digits joined, lower-case words kept."""
    t = text.replace("-", " ")
    words = re.findall(r"[A-Za-z]+|\d+[.,]?\d*", t)
    out, cur = [], ""
    for w in words:
        lw = w.lower()
        if lw in _NUM or re.fullmatch(r"\d+", lw):
            cur += _NUM.get(lw, lw); continue
        if lw in _ALPHA:
            cur += lw[0].upper(); continue
        if cur:
            out.append(cur); cur = ""
        out.append(w)
    if cur:
        out.append(cur)
    return " ".join(out)


def extract(text):
    """Key items for the screen: callsign, runway, flight level, heading, QNH, squawk, frequency, action."""
    if not text:
        return {}
    n = normalise(text)
    low = n.lower()
    info = {}
    m = re.search(r"\b(" + "|".join(sorted(_AIRLINES, key=len, reverse=True)) + r")\s?([0-9][0-9A-Z]{0,4})\b", low + " ",
                  re.I)
    if m:
        info["callsign"] = (m.group(1).upper() + " " + m.group(2).upper())
    else:
        m = re.search(r"\b(I[A-Z]{4})\b", n)                         # Italian registration I-ABCD
        if m:
            info["callsign"] = m.group(1)
    for key, rx in (("runway", r"(?:runway|pista)\s?(\d{1,2}\s?(?:left|right|center|l|r|c|sinistra|destra)?)"),
                    ("FL", r"(?:flight level|livello(?: di volo)?)\s?(\d{2,3})"),
                    ("alt", r"(\d{3,5})\s?(?:feet|ft)"),
                    ("hdg", r"(?:heading|prua)\s?(\d{3})"),
                    ("QNH", r"qnh\s?(\d{3,4})"),
                    ("squawk", r"(?:squawk|transponder)\s?([0-7]{4})"),
                    ("freq", r"\b(1[1-3]\d[.,]\d{1,3})\b"),
                    ("wind", r"wind\s?(\d{3})\s?(?:degrees)?\s?(\d{1,2})\s?(?:knots|kt)")):
        m = re.search(rx, low)
        if m:
            info[key] = "/".join(g.upper() for g in m.groups() if g)
    for kw in ("mayday", "pan pan", "go around", "autorizzato all atterraggio", "autorizzato al decollo",
               "riattaccate", "allineatevi", "contattate", "salite", "scendete", "cleared to land", "cleared for takeoff", "cleared for take off",
               "line up and wait", "hold short", "taxi", "descend", "climb", "contact", "cleared", "pushback",
               "startup", "start up", "report", "readback", "roger", "wilco"):
        if kw in low:
            info["action"] = kw
            break
    # who is talking (guess): ATC usually starts with the callsign, a pilot usually ends with it
    # who is talking (guess): a pilot calls the station first ("Linate tower, ITA 123 ...") or ends with
    # the callsign (read-back); ATC starts with the aircraft's callsign
    cs = info.get("callsign", "").split(" ")[0].lower()
    first = low.split(" ", 1)[0] if low else ""
    if first in ("linate", "malpensa", "milano", "milan", "tower", "ground", "radar", "delivery", "approach",
                 "buongiorno", "buonasera", "torre"):
        info["who"] = "pilot?"
    elif cs:
        info["who"] = "ATC?" if first.startswith(cs[:3]) else ("pilot?" if cs[:3] in low[-25:] else "")
    if "mayday" in low or "pan pan" in low:
        info["alert"] = "EMERGENCY CALL"
    return info

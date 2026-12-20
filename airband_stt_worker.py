"""
Whisper in its own process (started by airband_stt.Transcriber).

Why a separate process: on Windows, faster-whisper's native libraries (CTranslate2, tokenizers, and
FFmpeg through PyAV) can clash with DLLs that UHD has already loaded in the main program
("WinError 127: the specified procedure could not be found"). Here UHD is never imported.

Protocol: stdin  <- one JSON line {"id": n, "len": samples} followed by len float32 samples (16 kHz)
          stdout -> JSON lines: {"state": "..."} or {"id": n, "text": "...", "conf": x}
Full errors go to airband_stt_error.log next to this file.
"""
import os
import sys
import json
import types
import time
import traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ERR = os.path.join(HERE, "airband_stt_error.log")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")      # tolerate two OpenMP runtimes (MKL + CTranslate2)


PROMPT_IT = ("Controllo del traffico aereo, Milano. Linate torre, Malpensa torre, Milano radar, buongiorno, "
             "buonasera, autorizzato all'atterraggio, autorizzato al decollo, allineatevi e attendete, pista 35, "
             "QNH 1013, transponder 7000, livello di volo, salite, scendete, prua, nodi, contattate, ricevuto, "
             "ITA Airways, Alitalia, easyJet, Ryanair, Volotea, Neos, Aeroitalia, Air Dolomiti.")


def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def log_error(where):
    with open(ERR, "a", encoding="utf-8") as f:
        f.write(f"--- {where}\n{traceback.format_exc()}\n")


def import_whisper():
    """Import faster-whisper; if PyAV (only used to decode audio files, which we never do) is the part
    that fails, stand in a dummy module and try again."""
    try:
        from faster_whisper import WhisperModel
        return WhisperModel
    except Exception:
        log_error("import faster_whisper")
    for m in [k for k in sys.modules if k.startswith("faster_whisper") or k == "av" or k.startswith("av.")]:
        del sys.modules[m]
    sys.modules["av"] = types.ModuleType("av")              # decode_audio() is never called
    from faster_whisper import WhisperModel                 # if this still fails, the error is elsewhere
    return WhisperModel


def main():
    model_name = sys.argv[1] if len(sys.argv) > 1 else "small"
    lang = sys.argv[2] if len(sys.argv) > 2 else "en"
    lang = "it+en" if lang in ("", "auto", "None", "it+en") else lang
    prompt = sys.argv[3] if len(sys.argv) > 3 else None
    send({"state": f"loading Whisper '{model_name}' (first time: downloads the model)..."})
    try:
        WhisperModel = import_whisper()
    except Exception as ex:
        log_error("import faster_whisper")
        send({"state": f"speech-to-text OFF: {str(ex)[:70]}  (details: airband_stt_error.log)"})
        return
    model = None
    for attempt in range(1, 7):                  # an interrupted download resumes where it stopped
        try:
            model = WhisperModel(model_name, device="cpu", compute_type="int8")
            break
        except Exception as ex:
            log_error(f"load model, attempt {attempt}")
            send({"state": f"model download interrupted - retrying ({attempt}/6)..."})
            time.sleep(min(60, 10 * attempt))
    if model is None:
        send({"state": "speech-to-text OFF: model download failed - run launchers\\download_whisper_model.bat"})
        return
    send({"state": f"Whisper '{model_name}' ready"})
    inp = sys.stdin.buffer
    while True:
        line = inp.readline()
        if not line:
            return
        hdr = json.loads(line)
        audio = np.frombuffer(inp.read(4 * hdr["len"]), np.float32)
        try:
            use = lang
            if lang == "it+en":                        # Milan traffic: Italian or English, decide per clip
                try:
                    _, _, probs = model.detect_language(audio)
                    p = dict(probs)
                    use = "it" if p.get("it", 0) >= p.get("en", 0) else "en"
                except Exception:
                    use = None
            pr = PROMPT_IT if use == "it" else prompt
            segs, _ = model.transcribe(audio, language=use, beam_size=5, initial_prompt=pr,
                                       condition_on_previous_text=False, vad_filter=False,
                                       without_timestamps=True)
            parts, lp = [], []
            for s in segs:
                if s.no_speech_prob > 0.6 and s.avg_logprob < -0.8:
                    continue
                parts.append(s.text.strip()); lp.append(s.avg_logprob)
            text = " ".join(parts).strip()
            conf = float(np.exp(np.mean(lp))) if lp else 0.0
            send({"id": hdr["id"], "text": text, "conf": conf, "lang": use or "?"})
        except Exception as ex:
            log_error("transcribe")
            send({"id": hdr["id"], "text": "", "conf": 0.0, "error": str(ex)[:80]})


if __name__ == "__main__":
    main()

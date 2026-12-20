# Manual: B210 Airband Listener

## 1. How it works

```
antenna ─► RF A RX2 ─► B210 (AD9361, LO at the centre of the group) ─► USB 3 ─► PC
                                                                         │
   one FFT per block (overlap-save, 262 144 points) ◄────────────────────┘
        │
        ├─► channel 1: bins ±3.4 kHz → small inverse FFT → ~39 kHz baseband → AM envelope → squelch → clip
        ├─► channel 2: ...
        └─► channel N
                              clip (16 kHz audio) ─► Whisper (offline) ─► text ─► key items ─► screen + log
```

- **Channel plan.** The receiver rate is the smallest of 2 / 4 / 5 / 8 / 10 / 12.5 / 16 / 20 MS/s that
  covers the group with a margin. The centre is moved so that no channel sits on the receiver's own DC
  spike (LO leakage).
- **Channelizer.** Instead of one filter per channel, the whole block is transformed once and each
  channel takes only its own bins. That's what makes 9–13 channels at once cheap enough for Python:
  9 channels at 5 MS/s take about a third of real time.
- **AM demodulation (coherent).** The carrier is found (its frequency offset too, up to ±3 kHz), moved to
  0 Hz and extracted with a ±40 Hz filter. The signal is projected onto it, divided by the carrier level
  and band-passed to 300–3400 Hz. Below the noise this stays 3–4 dB more intelligible than an envelope
  detector; on strong signals the two are identical.
- **Squelch (carrier detector).** An AM transmission puts much of its power into one steady carrier. In
  every block the strongest 15.6 Hz bin within ±3 kHz of the channel is compared with the median of the
  empty spectrum 10–40 kHz either side. This opens reliably on signals **6 dB below** the channel noise,
  where a power-based squelch stays shut. (The earlier receiver used the same idea.) The channel opens when
  this is more than *Squelch dB* (default 6) and closes
  1.5 s after it drops (with hysteresis: it stays open down to half the threshold). The bar per channel shows the level; the dashed line is the squelch.
- **Clean-up.** A streaming noise reducer learns the channel's steady hiss and attenuates it (with a floor,
  so the voice keeps a natural sound), then an automatic level control with a soft limiter keeps the
  volume even without clipping. Both the speakers and Whisper get this cleaned audio.
- **Clips.** A clip starts 0.25 s before the squelch opened and ends when it closes. Clips shorter than
  0.6 s are ignored, and longer than 25 s are split. ATIS (continuous broadcast) is transcribed at most
  every 5 minutes.
- **Language.** Each clip is checked for Italian or English first, then transcribed in that language with a
  matching vocabulary hint. Forcing English on Italian speech produces confident nonsense.
- **Speech-to-text.** [faster-whisper](https://github.com/SYSTRAN/faster-whisper) runs Whisper on the
  CPU in int8, in its **own process** (`airband_stt_worker.py`). On Windows its native libraries can clash
  with DLLs that UHD loads (`WinError 127`), so the two never share a process. If Whisper still can't
  start, the header says so and the full error is in `airband_stt_error.log`. The prompt lists Milan stations, airlines and standard phraseology, which helps with
  callsigns and numbers. Obvious hallucinations on noise ("Thank you.") are dropped.
- **Key items.** ATC numbers ("one two tree", "fife", "niner") and phonetic letters ("Papa Mike" → PM)
  are normalised first, then patterns pick out the callsign, runway, flight level, altitude, heading,
  QNH, squawk, frequency, wind and the instruction.
- **Who is talking** is only a guess. A pilot usually starts with the station name ("Linate tower,
  ITA 123 ...") or ends with the callsign (a read-back); ATC usually starts with the callsign. It is shown
  as `pilot?` or `ATC?`.

## 2. Antenna and connections

- **Port: RF A RX2.** Receive only; nothing is ever transmitted.
- The 2.4 GHz antennas from the Bluetooth work are far too short for 118–137 MHz.
- Good options, from cheapest:
  - **Telescopic whip** pulled out to about **58 cm** (a quarter wave at 127 MHz) on an SMA adapter:
    fine for the airports' strong signals, indoors near a window.
  - **DIY quarter-wave ground plane:** a 58 cm vertical wire and 3–4 sloping 58 cm radials on an SO-239
    or N connector. Cheap and very effective outdoors or on a balcony.
  - **Discone** (25–1300 MHz type): covers the whole band and more; the classic scanner antenna.
- Height and line of sight matter more than anything else. Aircraft in the air are heard from far away;
  ground frequencies (121.8 / 121.9) need a good view towards the airport.
- **FM broadcast filter.** Milan has very strong FM stations at 88–108 MHz, just below the air band.
  If the spectrum shows a raised floor or ghost signals, lower the RX gain or add an **FM band-stop
  filter** in front of the B210.

## 3. Using it

- **Channel group** (bottom middle): switches the receiver to another set of channels. The
  **125.625 (single channel)** group needs only 2 MS/s: the best start for checking the antenna.
  "All Milano" needs 20 MS/s: if the header shows *dropped* or *overflows*, the PC can't keep up, so use a
  smaller group (dropped samples show up as short horizontal dashes across the waterfall).
- **RX gain:** start around 40–55 dB. Too high: the floor rises and strong FM or nearby signals create
  false activity. Too low: weak aircraft are lost.
- **Squelch dB:** 8 dB by default. Raise it if channels open on noise; lower it to catch weak aircraft
  (more empty clips).
- **Listening:** all open channels play mixed together. Click a channel row to hear only that one (click
  more rows to add); **Hear all** resets.
- **Open sq.** (open squelch) plays the selected channels all the time, static included. Use it to check
  the antenna: with a working antenna you hear hiss change when you touch or move it, and voices come
  through even when they are too weak to open the squelch. In a one-channel group it is on by default.
- **Pause** stops processing; **Clear** empties the transcript list (the log file is kept).
- Header: current group, clips captured, clips waiting for transcription, Whisper state.

### Settings (`config.json`)

| Key | Default | Meaning |
|-----|---------|---------|
| `group` | Milano towers & ground | last group used |
| `rx_gain` | 60 | RX gain in dB (0–76) |
| `squelch_db` | 6 | squelch threshold (carrier above the neighbouring noise) |
| `stt_model` | `small` | `tiny` / `base` (faster, worse), `small`, `medium` (better, slower), or the path / name of an ATC-fine-tuned CTranslate2 Whisper model |
| `language` | `it+en` | `it+en`: decide per transmission between Italian and English (Milan traffic uses both), with an Italian or English vocabulary hint to match; or force `it` / `en` |
| `audio` | true | play audio through the speakers |
| `save_audio` | false | also save every clip as a WAV in `clips/` |
| `channels_file` | `channels_milano.json` | channel list |

## 4. Troubleshooting

**First test:** pick **ATIS test (always talking)** (Malpensa) or **ATIS test Linate**. ATIS is a recorded
weather message broadcast non-stop, so you should hear a voice at any time of day. If you hear only
noise there, the problem is reception (antenna, position, gain), not the app. A quiet frequency such as a
sector or a tower at night can be silent for minutes, which is normal.


| You see | Likely cause | Try |
|---|---|---|
| All channel bars near 0 dB, nothing opens | no signal reaches the receiver | VHF antenna on **RF A RX2**, near a window or outside; RX gain 55–65; **Open sq.** to listen |
| A fixed line at exactly 120.000 MHz | the B210's own 40 MHz clock (×3) | harmless unless a channel sits on it |
| Raised, lumpy floor; channels open on nothing | overload, often FM broadcast (88–108 MHz) | lower RX gain; FM band-stop filter |
| *dropped* / *overflows* in the header | PC too slow for the group's sample rate | smaller group |
| *speech-to-text OFF: model download failed* / *cached snapshot is incomplete* | the one-time model download (~480 MB) was cut off | run `launchers\download_whisper_model.bat` and wait for *Done*; it resumes after each interruption |
| *speech-to-text OFF* | Whisper could not load | read `airband_stt_error.log`; `pip install -U faster-whisper` in the `uhd` environment |

## 5. Limits

- **Accuracy.** Expect most callsigns and numbers to come through on clear transmissions, and garbled
  text on weak or clipped ones. The `small` model is a balance between speed and accuracy on a laptop
  CPU. `medium` or an ATC-fine-tuned model is better but several times slower.
- **Speed.** Each clip takes roughly 0.3–1× its length to transcribe with `small` on a recent laptop CPU.
  In busy periods, clips queue up ("to transcribe N" in the header) and catch up later.
- **Bandwidth.** One group must fit in 20 MS/s (the B210 can do more, but Python can't keep up). The whole
  Milan air band (118–136.4 MHz) just fits in the "All Milano" group.
- **Coverage.** Only the channels in the list are demodulated, though the spectrum and waterfall show
  everything in the captured slice.
- **Simulation.** `--sim` makes synthetic voice-like transmissions and *simulated* transcripts (marked
  `[SIM]`), to try the screen without the board. `--sim --wav recording.wav` replays a real recording on
  random channels, so you can test the whole chain, Whisper included, without an antenna.

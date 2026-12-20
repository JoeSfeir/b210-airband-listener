# B210 Airband Listener

Listen to VHF air-band radio (118–137 MHz, AM) around Milan with an Ettus/NI **USRP B210**. Every
channel in a group is received **at the same time**, and each transmission is turned into **text on
screen**, with the key items pulled out: callsign, runway, flight level, heading, QNH, squawk, frequency
change, and the instruction (cleared to land, line up and wait, ...).

![The listener in simulation: spectrum and waterfall, channel activity, and the transcripts](docs/images/airband_sim.png)

> 📻 **Receive only.** This program never transmits. Antenna on **RF A RX2**.
>
> ⚖️ **Keep it private.** Rules on listening to aviation radio differ by country, and the ITU Radio
> Regulations (Article 17, secrecy) ask countries to forbid passing on what is heard on channels not
> meant for the public. The log and any recordings stay on your PC (they are excluded from git).
> Don't publish them.
>
> ⚠️ **Not an aviation tool.** Speech recognition on noisy radio makes mistakes. Never rely on it for
> anything operational.

## What it does

| Part | What happens |
|------|--------------|
| **Receiver** | The B210 captures one wide slice of the band (5–20 MS/s, chosen to cover the group). |
| **Channelizer** | One large FFT per block, then every channel is cut out (±3.4 kHz, safe for 8.33 kHz spacing). |
| **AM + squelch** | Envelope detector; the squelch opens when the carrier rises above that channel's own noise floor. |
| **Clips** | One transmission = one audio clip (16 kHz). Optional audio out: all channels, or click a channel to hear only it. |
| **Speech-to-text** | Offline **Whisper** (faster-whisper, int8 on the CPU) with an ATC vocabulary prompt (local airports, airlines, phraseology). |
| **Key items** | Numbers spoken the ATC way ("tree", "fife", "niner", phonetic letters) are normalised, then callsign / runway / FL / QNH / squawk / heading / frequency / instruction are extracted, with a guess of who is speaking (pilot or ATC). Emergency calls are shown in red. |
| **Log** | `airband_log.csv`: time, frequency, channel, duration, signal level, speaker guess, callsign, items, text. |

A **125.625 MHz** single-channel group is included. Channel groups for Milan are in [`channels_milano.json`](channels_milano.json): towers and ground for
Linate and Malpensa, each airport alone, Milano radar/approach, and everything at once (20 MS/s,
heavy). Frequencies change: check the current Italian AIP and edit the file.

## Quick start

```bash
conda activate uhd                     # the same environment as the Bluetooth suite
pip install -r requirements.txt        # adds faster-whisper and sounddevice
python airband.py --sim                # try it without the board
python airband.py                      # live: B210 + VHF antenna on RF A RX2
```

On Windows, double-click `launchers\airband_run.bat` (live) or `launchers\airband_SIMULATION.bat`.
The first live start downloads the Whisper model once (`small`, about 0.5 GB); after that everything
runs offline. If the connection cuts that download, run `launchers\download_whisper_model.bat`: it
retries and resumes until the model is complete.

Settings are saved in `config.json` (created on first run): channel group, RX gain, squelch, Whisper
model (`tiny` / `base` / `small` / `medium`, or an ATC-fine-tuned CTranslate2 model), language
(`en`, `it` or `auto`), audio on/off and `save_audio` (off by default).

Read the [manual](docs/manual.md) for the antenna, settings and limits.

## Files

```
airband.py               App: radio, threads, screen
airband_dsp.py           Channel planning, FFT channelizer, AM demodulator, squelch, clips (+ simulation)
airband_stt.py           Transcriber (talks to the worker), ATC prompt, number/phonetic normalising, key items
airband_stt_worker.py    Whisper in its own process (keeps its DLLs apart from UHD's on Windows)
channels_milano.json     Channel groups (edit for other areas)
launchers/               Windows launchers (live + simulation)
docs/manual.md           How it works, antenna, settings, limits
```

## License

MIT, see [LICENSE](LICENSE).

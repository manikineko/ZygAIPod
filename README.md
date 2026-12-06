# ZygAIPod v1.0

Fully offline AI assistant for **Apple A1367 (iPod touch 4th generation, Apple A4 800 MHz ARMv7 + NEON, 256 MB RAM)** running **iOS 6.1.6**, built on the **Manikineko LLC / ZygAI** stack.

## Download

Get the compiled `.ipa` packages from [**Releases**](https://github.com/manikineko/ZygAIPod/releases/tag/v1.0):

- **`ZygAIPod.ipa`** (226 MB) — full package with SmolLM2-135M-Instruct Q4_0, stories15M Q4_0, and 234K Simple English Wikipedia (`facts.zkb`).
- **`ZygAIPod-lite.ipa`** (179 KB) — app only (add your own `.zym` models and `facts.zkb` via iTunes File Sharing or SSH into `Documents/zygai/`).

## Features

- **Real 135M Offline Chat LLM (`SmolLM2-135M-Instruct` Q4_0):**
  - `smollm2-135m-q4.zym` (81.2 MB zero-copy `mmap`, only **4.8 MB** working RAM with `int8` KV cache) — default model with **multi-turn ChatML memory**.
  - Runs at **~23.6 chars/s (~5.9 BPE tok/s)** on a real 2010 Apple A1367 thanks to a custom **4-row pure-NEON Cortex-A8** `Q4_0 × Q8_0` kernel.
- **15M Story Generator (`stories15M` Q4_0):**
  - `stories15m-q4.zym` (9.6 MB `mmap`, **1.1 MB** working RAM) — Karpathy's 15M TinyStories Llama-2 model.
- **Instant 47-Tool Router (<1 ms):**
  - Exact 64-bit calculator, unit converter, live local clock, live iOS battery %, prime checker, square roots, Roman numerals, binary/hex, letter counter, reverse, Morse code, date math, stopwatch, dice/coin/RPS, and 4 persistent notes (`Documents/zygai/note.txt`).
- **Offline Encyclopedia (RAG, ~4 ms):**
  - `facts.zkb` (234,022 Simple English Wikipedia articles, streamed from flash in ~48 KB RAM) with follow-ups, typo correction, disambiguation, and up to 3 tappable quick answers.
- **Auto-Speak („Offline Retro Siri“) & Formant TTS:**
  - Built-in integer-only Klatt formant speech synthesizer (11,025 Hz 16-bit mono PCM streamed via iOS 6 `AudioQueue`). Tap **Speak** on any reply or turn on **Auto-Speak** in **More** / **Profile & Settings**.
- **Two Switchable Themes:**
  - **Classic iOS 6** and **Retro Terminal** (dark CRT theme with phosphor-green monospace bubbles).
- **Persistent Chat History & Export:**
  - Restores your conversation and SmolLM2 multi-turn context across launches (`Documents/zygai/chat_history.plist`), and exports readable transcripts to `Documents/zygai/chat_export.txt` + clipboard.
- **iTunes File Sharing (`UIFileSharingEnabled`):**
  - Drop custom `.zym` models or `facts.zkb` into `Documents/zygai/` via iTunes File Sharing or SSH and tap **Rescan** in **Models**.

## Convert Custom Llama / SmolLM Models (`tools/`)

```bash
gcc -O3 tools/quantize_q4.c -o quantize_q4 -lm
python3 tools/convert_qllama.py --quant-bin ./quantize_q4 smollm --dir <hf_model_dir> --out my-model.zym --name "My Model"
```

## Install on Jailbroken A1367 (iOS 6.1.6 + AppSync)

Install `ZygAIPod.ipa` via `ideviceinstaller -i ZygAIPod.ipa`, Sideloadly / 3uTools / iFunBox, or over SSH (`appinst` / Filza / iFile).

# VoiceClonning

Local OmniVoice voice cloning project with:

- a CLI for quick generation
- a Gradio studio for trimming, transcribing, and generating
- safer defaults for Apple Silicon memory pressure

## Launch The GUI

```bash
uv run python app.py
```

Then open the local URL shown in the terminal.

## Auto-Restart Dev Mode

If you want the app to restart automatically after code changes:

```bash
uv run voiceclone-dev
```

This watches the project for changes to `.py`, `.toml`, and `.md` files and relaunches the Gradio app automatically.

The studio lets you:

- run OmniVoice in `clone`, `design`, or `auto` mode
- upload or record a reference clip for clone mode
- trim the active region and preview it
- inspect duration, sample rate, RMS, and peak level
- auto-transcribe the trimmed clip in clone mode
- switch between multiple ASR backends, including Uzbek-specific models
- generate speech with practical controls

Generated files are saved under `outputs/generated`, and trimmed reference clips are saved under `outputs/trimmed`.

## Run From The CLI

If you already know the exact transcript of the reference audio:

```bash
uv run python main.py \
  --text "Salom, bu ovoz klonlash sinovi." \
  --language uz \
  --ref-audio ref.wav \
  --ref-text "YOUR EXACT REFERENCE TRANSCRIPT"
```

If you omit `--ref-text`, the script transcribes the reference clip first and keeps ASR off MPS by default.

## OmniVoice Modes

- `clone`: uses reference audio and optional reference transcript to match a speaker
- `design`: no reference audio, uses a style instruction such as `female, warm tone, medium pitch`
- `auto`: no reference audio or style instruction, lets OmniVoice pick a default voice

Examples:

```bash
uv run python main.py --text "Salom dunyo" --synthesis-mode auto
```

```bash
uv run python main.py \
  --text "Salom dunyo" \
  --synthesis-mode design \
  --instruct "female, warm tone, medium pitch"
```

```bash
uv run python main.py \
  --text "Salom dunyo" \
  --synthesis-mode clone \
  --ref-audio ref.wav \
  --ref-text "REFERENCE TRANSCRIPT"
```

## Try Standalone Uzbek TTS Models

There is also a separate runner for trying non-OmniVoice Uzbek TTS models:

```bash
uv run --script uzbek_tts.py --model mms --text "Салом, бу оддий ўзбек TTS синови."
```

This script is intentionally isolated from the main project environment because `qwen-tts` and `omnivoice` require incompatible `transformers` versions.

Supported standalone models:

- `sayro` -> `uzlm/sayro-tts-1.7B`
- `mms` -> `facebook/mms-tts-uzb-script_cyrillic`

Notes:

- `sayro` is wired for regular TTS by default and will attempt voice cloning if you pass `--ref-audio`. If the checkpoint or runtime does not support cloning cleanly, the script raises a clear error instead of silently falling back.
- `sayro` requires Hugging Face access approval before you can download it locally.
- `mms` is regular single-speaker Uzbek TTS only and ignores cloning inputs.
- `mms` is the Cyrillic-script Uzbek checkpoint, so Cyrillic Uzbek text is the safest input format there.
- Example clone attempt with Sayro:

```bash
uv run --script uzbek_tts.py \
  --model sayro \
  --text "Salom, men yangi ovoz bilan gapiryapman." \
  --ref-audio ref.wav \
  --ref-text "REFERENCE TRANSCRIPT"
```

Generation backend:

- `omnivoice`: zero-shot voice cloning from a reference clip.

Built-in ASR choices now include:

- `openai/whisper-large-v3`
- `openai/whisper-large-v3-turbo`
- `openai/whisper-medium`
- `Kotib/uzbek_stt_v1`
- `OvozifyLabs/whisper-small-uz-v1`
- `openbank-uz/commonvoice-extended-uzbek-transformers`

Notes:

- `Kotib/uzbek_stt_v1` and `OvozifyLabs/whisper-small-uz-v1` run through the Hugging Face `transformers` ASR pipeline.
- `openbank-uz/commonvoice-extended-uzbek-transformers` is loaded through SpeechBrain instead of the `transformers` pipeline.
- The `openbank-uz` model may require access approval on Hugging Face before it can be downloaded locally.

## Notes For This Mac

- On 16 GB Apple Silicon machines, Whisper plus OmniVoice on MPS can run out of memory.
- This project now transcribes on CPU by default when generation targets MPS.
- If generation still exhausts MPS memory, it automatically retries on CPU.
- For the best clone quality, use a clean 3 to 10 second clip with one speaker and low background noise.

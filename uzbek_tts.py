# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "accelerate",
#   "qwen-tts",
#   "soundfile>=0.13.1",
#   "torch",
#   "transformers>=4.57.3,<4.58",
# ]
# ///

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import soundfile as sf
import torch


MODEL_CHOICES = {
    "sayro": "uzlm/sayro-tts-1.7B",
    "mms": "facebook/mms-tts-uzb-script_cyrillic",
}

SAYRO_DEFAULT_SPEAKER = "sayro"


def get_best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def normalize_device_choice(device: str | None) -> str:
    if not device or device == "auto":
        return get_best_device()
    return device


def get_dtype(device: str) -> torch.dtype:
    if device == "cuda":
        return torch.bfloat16
    if device == "mps":
        return torch.float16
    return torch.float32


def build_output_path(output: str | None, text: str, model_key: str) -> Path:
    if output:
        return Path(output)

    stem = "".join(ch.lower() if ch.isalnum() else "-" for ch in text[:40]).strip("-")
    stem = stem or "uzbek-tts"
    return Path(f"{model_key}-{stem}.wav")


def generate_with_sayro(
    *,
    text: str,
    output_path: Path,
    device: str,
    language: str,
    ref_audio: str | None,
    ref_text: str | None,
    speaker: str,
    instruct: str | None,
    x_vector_only_mode: bool,
) -> None:
    from qwen_tts import Qwen3TTSModel

    resolved_device = normalize_device_choice(device)
    dtype = get_dtype(resolved_device)
    model_kwargs: dict[str, object] = {
        "device_map": resolved_device,
        "dtype": dtype,
    }
    if resolved_device == "cuda":
        model_kwargs["attn_implementation"] = "flash_attention_2"

    logging.info("Loading Sayro on %s with %s", resolved_device, dtype)
    model = Qwen3TTSModel.from_pretrained(MODEL_CHOICES["sayro"], **model_kwargs)

    with torch.inference_mode():
        if ref_audio:
            logging.info("Using Sayro in voice-clone mode.")
            clone_kwargs: dict[str, object] = {
                "text": text,
                "language": language,
                "ref_audio": ref_audio,
                "x_vector_only_mode": x_vector_only_mode,
            }
            if ref_text:
                clone_kwargs["ref_text"] = ref_text
            elif not x_vector_only_mode:
                raise ValueError(
                    "Sayro clone mode needs --ref-text unless you pass --x-vector-only."
                )

            try:
                wavs, sample_rate = model.generate_voice_clone(**clone_kwargs)
            except Exception as exc:
                raise RuntimeError(
                    "Sayro cloning failed. This checkpoint is documented mainly for "
                    "custom voice TTS, so cloning may not be supported in your runtime."
                ) from exc
        else:
            logging.info("Using Sayro in custom Uzbek TTS mode.")
            wavs, sample_rate = model.generate_custom_voice(
                text=text,
                language=language,
                speaker=speaker,
                instruct=instruct or "",
            )

    sf.write(str(output_path), wavs[0], sample_rate)


def generate_with_mms(
    *,
    text: str,
    output_path: Path,
    device: str,
) -> None:
    from transformers import AutoTokenizer, VitsModel

    resolved_device = normalize_device_choice(device)
    if resolved_device == "mps":
        model_device = torch.device("mps")
    elif resolved_device == "cuda":
        model_device = torch.device("cuda")
    else:
        model_device = torch.device("cpu")

    logging.info("Loading MMS Uzbek TTS on %s", resolved_device)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_CHOICES["mms"])
    model = VitsModel.from_pretrained(MODEL_CHOICES["mms"]).to(model_device)

    inputs = tokenizer(text, return_tensors="pt")
    inputs = {key: value.to(model_device) for key, value in inputs.items()}

    with torch.inference_mode():
        waveform = model(**inputs).waveform.squeeze(0).detach().cpu().numpy()

    sf.write(str(output_path), waveform, model.config.sampling_rate)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Try standalone Uzbek TTS models outside the main cloning app."
    )
    parser.add_argument(
        "--model",
        choices=sorted(MODEL_CHOICES),
        required=True,
        help="Which Uzbek TTS model to use.",
    )
    parser.add_argument(
        "--text",
        required=True,
        help="Text to synthesize.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output WAV path. Defaults to a generated filename in the current directory.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Inference device: auto, cpu, mps, or cuda.",
    )
    parser.add_argument(
        "--language",
        default="Uzbek",
        help="Target language for Sayro. Defaults to Uzbek.",
    )
    parser.add_argument(
        "--ref-audio",
        default=None,
        help="Optional reference audio for Sayro clone mode.",
    )
    parser.add_argument(
        "--ref-text",
        default=None,
        help="Optional transcript for Sayro clone mode.",
    )
    parser.add_argument(
        "--speaker",
        default=SAYRO_DEFAULT_SPEAKER,
        help="Sayro speaker id for regular TTS mode. Defaults to 'sayro'.",
    )
    parser.add_argument(
        "--instruct",
        default=None,
        help="Optional Sayro instruction such as 'Happy' or 'Neutral'.",
    )
    parser.add_argument(
        "--x-vector-only",
        action="store_true",
        default=False,
        help="For Sayro clone mode, skip transcript and clone using only speaker embedding.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()

    output_path = build_output_path(args.output, args.text, args.model)

    if args.model == "sayro":
        generate_with_sayro(
            text=args.text,
            output_path=output_path,
            device=args.device,
            language=args.language,
            ref_audio=args.ref_audio,
            ref_text=args.ref_text,
            speaker=args.speaker,
            instruct=args.instruct,
            x_vector_only_mode=args.x_vector_only,
        )
    elif args.model == "mms":
        if args.ref_audio:
            logging.warning("MMS Uzbek TTS is regular single-speaker TTS; ignoring --ref-audio.")
        if args.ref_text:
            logging.warning("MMS Uzbek TTS does not use --ref-text; ignoring it.")
        generate_with_mms(
            text=args.text,
            output_path=output_path,
            device=args.device,
        )
    else:
        raise ValueError(f"Unsupported model: {args.model}")

    logging.info("Saved output to %s", output_path)


if __name__ == "__main__":
    main()

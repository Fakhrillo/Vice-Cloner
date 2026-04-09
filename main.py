import argparse
import logging

from voice_clone_core import (
    generate_voice_clone,
    get_asr_model_choices,
    get_default_asr_device,
    get_synthesis_mode_choices,
    normalize_device_choice,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simple OmniVoice inference helper")
    parser.add_argument(
        "--text",
        required=True,
        help="Text to synthesize. Match this to your target language when possible.",
    )
    parser.add_argument(
        "--ref-audio",
        default=None,
        help="Reference audio path used for clone mode.",
    )
    parser.add_argument(
        "--ref-text",
        default=None,
        help="Exact transcript of the reference audio. If omitted in clone mode, ASR is used first.",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Optional language hint such as 'uz' or 'Uzbek'.",
    )
    parser.add_argument(
        "--synthesis-mode",
        default="clone",
        choices=get_synthesis_mode_choices(),
        help="OmniVoice mode: clone, design, or auto.",
    )
    parser.add_argument(
        "--instruct",
        default=None,
        help="Style instruction used in design mode, for example 'female, low pitch, british accent'.",
    )
    parser.add_argument(
        "--output-stem",
        default=None,
        help="Optional stem for the generated output filename.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Generation device: auto, cpu, or mps.",
    )
    parser.add_argument(
        "--asr-device",
        default="auto",
        help="ASR device: auto, cpu, or mps.",
    )
    parser.add_argument(
        "--asr-model",
        default="openai/whisper-large-v3",
        help=(
            "ASR model used when --ref-text is omitted. "
            f"Built-in options: {', '.join(get_asr_model_choices())}."
        ),
    )
    parser.add_argument("--num-step", type=int, default=32, help="Decoding steps.")
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=2.0,
        help="Classifier-free guidance scale.",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Speech speed multiplier.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional fixed output duration in seconds.",
    )
    parser.add_argument(
        "--denoise",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable prompt denoising when supported by the selected backend.",
    )
    parser.add_argument(
        "--preprocess-prompt",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Preprocess the reference audio before tokenizing it (OmniVoice only).",
    )
    parser.add_argument(
        "--postprocess-output",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Postprocess the generated waveform (OmniVoice only).",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()

    if args.asr_device == "auto":
        args.asr_device = get_default_asr_device(normalize_device_choice(args.device))

    result = generate_voice_clone(
        text=args.text,
        ref_audio=args.ref_audio,
        ref_text=args.ref_text,
        language=args.language,
        device=args.device,
        asr_device=args.asr_device,
        asr_model=args.asr_model,
        output_stem=args.output_stem,
        speed=args.speed,
        duration=args.duration,
        num_step=args.num_step,
        guidance_scale=args.guidance_scale,
        denoise=args.denoise,
        preprocess_prompt=args.preprocess_prompt,
        postprocess_output=args.postprocess_output,
        synthesis_mode=args.synthesis_mode,
        instruct=args.instruct,
    )

    logging.info("Saved output to %s", result.output_path)
    if result.reference_path is not None:
        logging.info("Reference clip used: %s", result.reference_path)
    if result.reference_text:
        logging.info("Reference transcript used: %s", result.reference_text)
    logging.info("Backend used: %s", result.backend_used)
    logging.info("Device used: %s", result.device_used)
    if result.note:
        logging.info("Note: %s", result.note)


if __name__ == "__main__":
    main()

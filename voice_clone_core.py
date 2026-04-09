from __future__ import annotations

import gc
import logging
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torchaudio
from omnivoice import OmniVoice
from pydub import AudioSegment
from transformers.models.whisper.tokenization_whisper import LANGUAGES, TO_LANGUAGE_CODE


ROOT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT_DIR / "outputs"
TRIMMED_DIR = OUTPUT_DIR / "trimmed"
GENERATED_DIR = OUTPUT_DIR / "generated"

_ACTIVE_OMNIVOICE_MODEL: OmniVoice | None = None
_ACTIVE_OMNIVOICE_DEVICE: str | None = None
_OMNIVOICE_AUTO_DEVICE_OVERRIDE: str | None = None
_ACTIVE_TRANSFORMERS_ASR_PIPELINE: object | None = None
_ACTIVE_TRANSFORMERS_ASR_MODEL_ID: str | None = None
_ACTIVE_TRANSFORMERS_ASR_DEVICE: str | None = None
_ACTIVE_SPEECHBRAIN_ASR: object | None = None
_ACTIVE_SPEECHBRAIN_MODEL_ID: str | None = None
_ACTIVE_SPEECHBRAIN_DEVICE: str | None = None


@dataclass(frozen=True)
class AsrModelSpec:
    model_id: str
    backend: Literal["transformers", "speechbrain"]
    style: Literal["whisper", "generic", "speechbrain"] = "generic"
    notes: str | None = None


@dataclass
class AudioInspection:
    path: Path
    duration_seconds: float
    sample_rate: int
    channels: int
    peak_dbfs: float
    rms_dbfs: float


@dataclass
class GenerationResult:
    output_path: Path
    reference_path: Path | None
    reference_text: str | None
    device_used: str
    backend_used: str
    note: str | None = None


ASR_MODEL_SPECS = {
    "openai/whisper-large-v3": AsrModelSpec(
        model_id="openai/whisper-large-v3",
        backend="transformers",
        style="whisper",
    ),
    "openai/whisper-large-v3-turbo": AsrModelSpec(
        model_id="openai/whisper-large-v3-turbo",
        backend="transformers",
        style="whisper",
    ),
    "openai/whisper-medium": AsrModelSpec(
        model_id="openai/whisper-medium",
        backend="transformers",
        style="whisper",
    ),
    "Kotib/uzbek_stt_v1": AsrModelSpec(
        model_id="Kotib/uzbek_stt_v1",
        backend="transformers",
        style="whisper",
    ),
    "OvozifyLabs/whisper-small-uz-v1": AsrModelSpec(
        model_id="OvozifyLabs/whisper-small-uz-v1",
        backend="transformers",
        style="whisper",
    ),
    "openbank-uz/commonvoice-extended-uzbek-transformers": AsrModelSpec(
        model_id="openbank-uz/commonvoice-extended-uzbek-transformers",
        backend="speechbrain",
        style="speechbrain",
        notes=(
            "This model uses SpeechBrain and may require Hugging Face access approval "
            "before it can be downloaded."
        ),
    ),
}


def ensure_output_dirs() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    TRIMMED_DIR.mkdir(exist_ok=True)
    GENERATED_DIR.mkdir(exist_ok=True)


def get_asr_model_choices() -> list[str]:
    return list(ASR_MODEL_SPECS)


def get_synthesis_mode_choices() -> list[str]:
    return ["clone", "design", "auto"]


def get_best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_dtype(device: str) -> torch.dtype:
    if device == "cuda":
        return torch.float16
    return torch.float32


def get_default_asr_device(model_device: str) -> str:
    if model_device == "mps":
        return "cpu"
    return model_device


def normalize_language(language: str | None) -> str | None:
    if language is None:
        return None
    normalized = language.strip()
    if not normalized or normalized.lower() == "auto":
        return None
    return normalized


def normalize_whisper_language(language: str | None) -> str | None:
    normalized = normalize_language(language)
    if normalized is None:
        return None

    lowered = normalized.lower()
    if lowered in TO_LANGUAGE_CODE:
        canonical_code = TO_LANGUAGE_CODE[lowered]
        return LANGUAGES.get(canonical_code, canonical_code)
    if lowered in LANGUAGES:
        return LANGUAGES[lowered]
    return lowered


def normalize_device_choice(device: str | None) -> str:
    if device is None or device == "auto":
        return get_best_device()
    return device


def normalize_synthesis_mode(mode: str | None) -> str:
    if mode is None:
        return "clone"
    normalized = mode.strip().lower()
    aliases = {
        "clone": "clone",
        "voice-clone": "clone",
        "voice_clone": "clone",
        "design": "design",
        "voice-design": "design",
        "voice_design": "design",
        "auto": "auto",
        "tts": "auto",
    }
    return aliases.get(normalized, normalized)


def resolve_generation_device(device: str | None) -> str:
    resolved_device = normalize_device_choice(device)
    if (device is None or device == "auto") and _OMNIVOICE_AUTO_DEVICE_OVERRIDE is not None:
        return _OMNIVOICE_AUTO_DEVICE_OVERRIDE
    return resolved_device
def get_asr_model_spec(asr_model: str) -> AsrModelSpec:
    if asr_model in ASR_MODEL_SPECS:
        return ASR_MODEL_SPECS[asr_model]

    if "whisper" in asr_model.lower():
        return AsrModelSpec(
            model_id=asr_model,
            backend="transformers",
            style="whisper",
        )

    return AsrModelSpec(
        model_id=asr_model,
        backend="transformers",
        style="generic",
    )


def is_mps_oom(exc: BaseException) -> bool:
    return "MPS backend out of memory" in str(exc)


def clear_device_memory(device: str) -> None:
    gc.collect()
    if device == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def unload_omnivoice_model() -> None:
    global _ACTIVE_OMNIVOICE_MODEL, _ACTIVE_OMNIVOICE_DEVICE
    if _ACTIVE_OMNIVOICE_MODEL is not None:
        old_device = _ACTIVE_OMNIVOICE_DEVICE
        _ACTIVE_OMNIVOICE_MODEL = None
        _ACTIVE_OMNIVOICE_DEVICE = None
        if old_device is not None:
            clear_device_memory(old_device)


def unload_asr_models() -> None:
    global _ACTIVE_TRANSFORMERS_ASR_PIPELINE
    global _ACTIVE_TRANSFORMERS_ASR_MODEL_ID
    global _ACTIVE_TRANSFORMERS_ASR_DEVICE
    global _ACTIVE_SPEECHBRAIN_ASR
    global _ACTIVE_SPEECHBRAIN_MODEL_ID
    global _ACTIVE_SPEECHBRAIN_DEVICE

    if _ACTIVE_TRANSFORMERS_ASR_PIPELINE is not None:
        old_device = _ACTIVE_TRANSFORMERS_ASR_DEVICE
        _ACTIVE_TRANSFORMERS_ASR_PIPELINE = None
        _ACTIVE_TRANSFORMERS_ASR_MODEL_ID = None
        _ACTIVE_TRANSFORMERS_ASR_DEVICE = None
        if old_device is not None:
            clear_device_memory(old_device)

    if _ACTIVE_SPEECHBRAIN_ASR is not None:
        old_device = _ACTIVE_SPEECHBRAIN_DEVICE
        _ACTIVE_SPEECHBRAIN_ASR = None
        _ACTIVE_SPEECHBRAIN_MODEL_ID = None
        _ACTIVE_SPEECHBRAIN_DEVICE = None
        if old_device is not None:
            clear_device_memory(old_device)


def _get_transformers_asr_pipeline(asr_model: str, asr_device: str) -> object:
    global _ACTIVE_TRANSFORMERS_ASR_PIPELINE
    global _ACTIVE_TRANSFORMERS_ASR_MODEL_ID
    global _ACTIVE_TRANSFORMERS_ASR_DEVICE

    if (
        _ACTIVE_TRANSFORMERS_ASR_PIPELINE is not None
        and _ACTIVE_TRANSFORMERS_ASR_MODEL_ID == asr_model
        and _ACTIVE_TRANSFORMERS_ASR_DEVICE == asr_device
    ):
        return _ACTIVE_TRANSFORMERS_ASR_PIPELINE

    from transformers import pipeline

    asr_dtype = torch.float16 if asr_device == "cuda" else torch.float32
    _ACTIVE_TRANSFORMERS_ASR_PIPELINE = pipeline(
        "automatic-speech-recognition",
        model=asr_model,
        dtype=asr_dtype,
        device_map=asr_device,
    )
    _ACTIVE_TRANSFORMERS_ASR_MODEL_ID = asr_model
    _ACTIVE_TRANSFORMERS_ASR_DEVICE = asr_device
    return _ACTIVE_TRANSFORMERS_ASR_PIPELINE


def _get_speechbrain_asr(asr_model: str, asr_device: str) -> object:
    global _ACTIVE_SPEECHBRAIN_ASR
    global _ACTIVE_SPEECHBRAIN_MODEL_ID
    global _ACTIVE_SPEECHBRAIN_DEVICE

    if (
        _ACTIVE_SPEECHBRAIN_ASR is not None
        and _ACTIVE_SPEECHBRAIN_MODEL_ID == asr_model
        and _ACTIVE_SPEECHBRAIN_DEVICE == asr_device
    ):
        return _ACTIVE_SPEECHBRAIN_ASR

    from speechbrain.inference.ASR import EncoderDecoderASR

    _ACTIVE_SPEECHBRAIN_ASR = EncoderDecoderASR.from_hparams(
        source=asr_model,
        run_opts={"device": asr_device},
    )
    _ACTIVE_SPEECHBRAIN_MODEL_ID = asr_model
    _ACTIVE_SPEECHBRAIN_DEVICE = asr_device
    return _ACTIVE_SPEECHBRAIN_ASR


def load_omnivoice_model(device: str) -> OmniVoice:
    global _ACTIVE_OMNIVOICE_MODEL, _ACTIVE_OMNIVOICE_DEVICE

    resolved_device = resolve_generation_device(device)
    if resolved_device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError(
            "MPS was requested but is not available in this PyTorch runtime. "
            "Choose CPU instead."
        )

    if _ACTIVE_OMNIVOICE_MODEL is not None and _ACTIVE_OMNIVOICE_DEVICE == resolved_device:
        return _ACTIVE_OMNIVOICE_MODEL

    unload_omnivoice_model()

    dtype = get_dtype(resolved_device)
    logging.info("Loading OmniVoice on %s with %s", resolved_device, dtype)
    _ACTIVE_OMNIVOICE_MODEL = OmniVoice.from_pretrained(
        "k2-fsa/OmniVoice",
        device_map=resolved_device,
        dtype=dtype,
    )
    _ACTIVE_OMNIVOICE_DEVICE = resolved_device
    return _ACTIVE_OMNIVOICE_MODEL


def inspect_audio(path: str | Path) -> AudioInspection:
    audio_path = Path(path)
    segment = AudioSegment.from_file(audio_path)

    duration_seconds = len(segment) / 1000.0
    sample_rate = segment.frame_rate
    channels = segment.channels

    raw = np.array(segment.get_array_of_samples()).astype(np.float32)
    if channels > 1:
        raw = raw.reshape(-1, channels)

    scale = float(1 << (8 * segment.sample_width - 1))
    normalized = raw / scale
    peak = float(np.max(np.abs(normalized))) if normalized.size else 0.0
    rms = float(np.sqrt(np.mean(np.square(normalized)))) if normalized.size else 0.0

    floor = 1e-8
    peak_dbfs = 20.0 * np.log10(max(peak, floor))
    rms_dbfs = 20.0 * np.log10(max(rms, floor))

    return AudioInspection(
        path=audio_path,
        duration_seconds=duration_seconds,
        sample_rate=sample_rate,
        channels=channels,
        peak_dbfs=peak_dbfs,
        rms_dbfs=rms_dbfs,
    )


def _slugify(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower())
    cleaned = cleaned.strip("-")
    return cleaned or "voice-clone"


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def prepare_reference_audio(
    ref_audio: str | Path,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
    output_stem: str = "reference",
) -> tuple[Path, AudioInspection, bool]:
    ensure_output_dirs()
    source_path = Path(ref_audio)
    segment = AudioSegment.from_file(source_path)
    duration_seconds = len(segment) / 1000.0

    start = max(0.0, min(start_seconds, duration_seconds))
    end = duration_seconds if end_seconds is None else min(end_seconds, duration_seconds)

    if end <= start:
        raise ValueError("Trim end must be greater than trim start.")

    is_full_clip = abs(start) < 1e-3 and abs(end - duration_seconds) < 1e-3
    if is_full_clip:
        return source_path, inspect_audio(source_path), False

    trimmed = segment[int(start * 1000) : int(end * 1000)]
    output_path = TRIMMED_DIR / f"{_timestamp()}-{_slugify(output_stem)}.wav"
    trimmed.export(output_path, format="wav")
    return output_path, inspect_audio(output_path), True


def _transcribe_with_transformers(
    ref_audio: str | Path,
    asr_model: str,
    asr_device: str,
    language: str | None,
    *,
    style: Literal["whisper", "generic"],
) -> str:
    pipe = _get_transformers_asr_pipeline(asr_model, asr_device)

    if style == "whisper":
        generate_kwargs = {"task": "transcribe"}
        if language:
            generate_kwargs["language"] = language
        result = pipe(str(ref_audio), generate_kwargs=generate_kwargs)
    else:
        result = pipe(str(ref_audio))

    ref_text = result["text"].strip()
    if not ref_text:
        raise RuntimeError("ASR returned an empty transcript for the reference audio.")
    return ref_text


def _transcribe_with_speechbrain(
    ref_audio: str | Path,
    asr_model: str,
    asr_device: str,
) -> str:
    try:
        recognizer = _get_speechbrain_asr(asr_model, asr_device)
    except ImportError as exc:
        raise RuntimeError(
            "This ASR model requires the optional 'speechbrain' dependency. "
            "Install project dependencies again after pulling the updated pyproject."
        ) from exc

    try:
        result = recognizer.transcribe_file(str(ref_audio))
    except Exception as exc:
        message = str(exc)
        if any(token in message.lower() for token in ("401", "403", "gated", "forbidden")):
            raise RuntimeError(
                "The selected openbank Uzbek ASR model appears to require Hugging Face "
                "access approval before download. Approve access on Hugging Face, then try again."
            ) from exc
        raise
    if isinstance(result, list):
        ref_text = " ".join(str(part).strip() for part in result if str(part).strip())
    else:
        ref_text = str(result).strip()

    if not ref_text:
        raise RuntimeError("ASR returned an empty transcript for the reference audio.")
    return ref_text


def transcribe_reference(
    ref_audio: str | Path,
    asr_model: str,
    asr_device: str,
    language: str | None,
) -> str:
    resolved_asr_device = normalize_device_choice(asr_device)
    spec = get_asr_model_spec(asr_model)
    normalized_language = normalize_whisper_language(language)

    logging.info(
        "Transcribing reference audio on %s using %s",
        resolved_asr_device,
        asr_model,
    )
    if spec.backend == "speechbrain":
        ref_text = _transcribe_with_speechbrain(
            ref_audio=ref_audio,
            asr_model=asr_model,
            asr_device=resolved_asr_device,
        )
    else:
        ref_text = _transcribe_with_transformers(
            ref_audio=ref_audio,
            asr_model=asr_model,
            asr_device=resolved_asr_device,
            language=normalized_language,
            style=spec.style,
        )

    logging.info("Reference transcript: %s", ref_text)
    return ref_text

def generate_voice_clone(
    text: str,
    ref_audio: str | Path | None,
    ref_text: str | None,
    language: str | None = None,
    device: str | None = None,
    asr_device: str | None = None,
    asr_model: str = "openai/whisper-large-v3",
    output_stem: str | None = None,
    speed: float | None = None,
    duration: float | None = None,
    num_step: int = 32,
    guidance_scale: float = 2.0,
    denoise: bool = True,
    preprocess_prompt: bool = True,
    postprocess_output: bool = True,
    synthesis_mode: str = "clone",
    instruct: str | None = None,
) -> GenerationResult:
    ensure_output_dirs()
    global _OMNIVOICE_AUTO_DEVICE_OVERRIDE

    if not text.strip():
        raise ValueError("Target text is required.")

    resolved_device = resolve_generation_device(device)
    normalized_language = normalize_language(language)
    resolved_synthesis_mode = normalize_synthesis_mode(synthesis_mode)
    if resolved_synthesis_mode not in get_synthesis_mode_choices():
        raise ValueError(
            f"Unsupported synthesis mode '{synthesis_mode}'. "
            f"Choose one of: {', '.join(get_synthesis_mode_choices())}."
        )
    if asr_device is None or asr_device == "auto":
        resolved_asr_device = get_default_asr_device(resolved_device)
    else:
        resolved_asr_device = normalize_device_choice(asr_device)

    file_stem = _slugify(output_stem or text[:40])
    output_path = GENERATED_DIR / f"{_timestamp()}-{file_stem}.wav"
    note_parts: list[str] = []
    device_used = resolved_device

    reference_text = ref_text.strip() if ref_text and ref_text.strip() else None

    if resolved_synthesis_mode == "clone" and ref_audio is None:
        raise ValueError("Reference audio is required in clone mode.")

    if resolved_synthesis_mode == "clone" and reference_text is None:
        reference_text = transcribe_reference(
            ref_audio=ref_audio,
            asr_model=asr_model,
            asr_device=resolved_asr_device,
            language=normalized_language,
        )

    model = load_omnivoice_model(resolved_device)
    generation_kwargs: dict[str, object] = {
        "text": text.strip(),
        "language": normalized_language,
        "num_step": num_step,
        "guidance_scale": guidance_scale,
        "denoise": denoise,
        "preprocess_prompt": preprocess_prompt,
        "postprocess_output": postprocess_output,
    }
    if resolved_synthesis_mode == "clone":
        generation_kwargs["ref_audio"] = str(ref_audio)
        generation_kwargs["ref_text"] = reference_text
    elif resolved_synthesis_mode == "design":
        if instruct and instruct.strip():
            generation_kwargs["instruct"] = instruct.strip()
        else:
            note_parts.append("Voice design mode ran without a style instruction, so the model had to infer a default voice.")
        if ref_audio is not None:
            note_parts.append("Reference audio was ignored in voice design mode.")
        if reference_text is not None:
            note_parts.append("Reference transcript was ignored in voice design mode.")
    else:
        if ref_audio is not None:
            note_parts.append("Reference audio was ignored in auto voice mode.")
        if reference_text is not None:
            note_parts.append("Reference transcript was ignored in auto voice mode.")
        if instruct and instruct.strip():
            note_parts.append("Style instruction was ignored in auto voice mode.")
    if speed is not None and speed != 1.0:
        generation_kwargs["speed"] = speed
    if duration is not None and duration > 0:
        generation_kwargs["duration"] = duration

    try:
        audio = model.generate(**generation_kwargs)
    except RuntimeError as exc:
        if resolved_device == "mps" and is_mps_oom(exc):
            logging.warning(
                "MPS ran out of memory during generation. Retrying on CPU."
            )
            if device is None or device == "auto":
                _OMNIVOICE_AUTO_DEVICE_OVERRIDE = "cpu"
            unload_omnivoice_model()
            model = load_omnivoice_model("cpu")
            device_used = "cpu"
            note_parts.append("Generation retried on CPU after MPS ran out of memory.")
            if device is None or device == "auto":
                note_parts.append("Auto device selection is pinned to CPU for the rest of this app session.")
            audio = model.generate(**generation_kwargs)
        else:
            raise

    torchaudio.save(str(output_path), audio[0], model.sampling_rate)

    return GenerationResult(
        output_path=output_path,
        reference_path=Path(ref_audio) if ref_audio is not None else None,
        reference_text=reference_text,
        device_used=device_used,
        backend_used="omnivoice",
        note=" ".join(note_parts) if note_parts else None,
    )

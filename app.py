from __future__ import annotations

import argparse
import logging

import gradio as gr

from voice_clone_core import (
    GenerationResult,
    generate_voice_clone,
    get_asr_model_choices,
    get_best_device,
    get_default_asr_device,
    get_synthesis_mode_choices,
    inspect_audio,
    normalize_device_choice,
    normalize_language,
    normalize_synthesis_mode,
    prepare_reference_audio,
    transcribe_reference,
)


LANGUAGE_CHOICES = [
    "Auto",
    "uz",
    "en",
    "ru",
    "tr",
    "kk",
    "ky",
    "tg",
]

DEVICE_CHOICES = ["auto", "cpu", "mps"]
ASR_MODEL_CHOICES = get_asr_model_choices()
SYNTHESIS_MODE_CHOICES = get_synthesis_mode_choices()
VOICE_DESIGN_PRESETS = {
    "Warm Female": "female, young adult, warm tone, medium pitch",
    "Low Male": "male, low pitch, calm, mature",
    "Whisper": "female, whisper, soft",
}


def field_header(title: str, hint: str | None = None) -> str:
    hint_html = f'<div class="field-hint">{hint}</div>' if hint else ""
    return f'<div class="field-title">{title}</div>{hint_html}'


def section_header(label: str, title: str) -> str:
    return f'<div class="section-label">{label}</div><h2 class="section-title">{title}</h2>'


NOTIFICATION_HEAD = """
<script>
window.voiceCloneStudio = window.voiceCloneStudio || {
  audioContext: null,
  normalizeNumber(value, fallback) {
    if (value === null || value === undefined || value === "") return fallback;
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : fallback;
  },
  normalizeOptionalNumber(value) {
    if (value === null || value === undefined || value === "") return null;
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : null;
  },
  normalizeTrimWindow(trimStart, trimEnd) {
    const start = this.normalizeNumber(trimStart, 0);
    const endCandidate = this.normalizeNumber(trimEnd, 30);
    return [start, Math.max(start, endCandidate)];
  },
  async ensureAudioReady() {
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    if (!AudioContextClass) return null;
    if (!this.audioContext) {
      this.audioContext = new AudioContextClass();
    }
    if (this.audioContext.state === "suspended") {
      try {
        await this.audioContext.resume();
      } catch (error) {
        return this.audioContext;
      }
    }
    return this.audioContext;
  },
  async playDoneSound() {
    const ctx = await this.ensureAudioReady();
    if (!ctx) return [];

    const now = ctx.currentTime + 0.02;
    const notes = [
      { freq: 659.25, duration: 0.12, delay: 0.00, gain: 0.05 },
      { freq: 830.61, duration: 0.16, delay: 0.11, gain: 0.045 },
      { freq: 987.77, duration: 0.20, delay: 0.25, gain: 0.04 },
    ];

    for (const note of notes) {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(note.freq, now + note.delay);
      gain.gain.setValueAtTime(0.0001, now + note.delay);
      gain.gain.exponentialRampToValueAtTime(note.gain, now + note.delay + 0.015);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + note.delay + note.duration);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(now + note.delay);
      osc.stop(now + note.delay + note.duration + 0.03);
    }
    return [];
  },
  async ensurePermission() {
    await this.ensureAudioReady();
    if (!("Notification" in window)) return "unsupported";
    if (Notification.permission === "default") {
      try {
        return await Notification.requestPermission();
      } catch (error) {
        return Notification.permission;
      }
    }
    return Notification.permission;
  },
  async maybeNotify(message, title = "Voice Clone Studio") {
    if (!message) return [];
    await this.playDoneSound();
    if (!("Notification" in window)) return [];
    const permission = await this.ensurePermission();
    const isBackgrounded = document.hidden || !document.hasFocus();
    if (permission === "granted" && isBackgrounded) {
      const notification = new Notification(title, {
        body: message,
        tag: "voice-clone-studio",
      });
      setTimeout(() => notification.close(), 6000);
    }
    return [];
  },
  normalizePreviewInputs(audioPath, trimStart, trimEnd) {
    const [safeStart, safeEnd] = this.normalizeTrimWindow(trimStart, trimEnd);
    return [audioPath, safeStart, safeEnd];
  },
  async normalizeTranscribeInputs(audioPath, trimStart, trimEnd, language, modelDevice, asrDevice, asrModel) {
    await this.ensurePermission();
    const [safeStart, safeEnd] = this.normalizeTrimWindow(trimStart, trimEnd);
    return [audioPath, safeStart, safeEnd, language, modelDevice, asrDevice, asrModel];
  },
  async normalizeGenerateInputs(
    text,
    audioPath,
    trimStart,
    trimEnd,
    refText,
    language,
    synthesisMode,
    instruct,
    modelDevice,
    asrDevice,
    asrModel,
    outputStem,
    numStep,
    guidanceScale,
    speed,
    duration,
    denoise,
    preprocessPrompt,
    postprocessOutput
  ) {
    await this.ensurePermission();
    const [safeStart, safeEnd] = this.normalizeTrimWindow(trimStart, trimEnd);
    return [
      text,
      audioPath,
      safeStart,
      safeEnd,
      refText,
      language,
      synthesisMode,
      instruct,
      modelDevice,
      asrDevice,
      asrModel,
      outputStem,
      this.normalizeNumber(numStep, 32),
      this.normalizeNumber(guidanceScale, 2.0),
      this.normalizeNumber(speed, 1.0),
      this.normalizeOptionalNumber(duration),
      denoise,
      preprocessPrompt,
      postprocessOutput,
    ];
  }
};
</script>
"""

APP_CSS = """
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700;1,9..40,400&family=DM+Mono:wght@400;500&display=swap');

:root {
  --bg:            #091015;
  --surface:       #121b22;
  --surface2:      #18232b;
  --surface3:      #0e171d;
  --border:        #253641;
  --border-strong: #34505d;
  --text:          #f2f7fb;
  --text2:         #9fb2bf;
  --accent:        #3dcfbc;
  --accent-light:  rgba(61, 207, 188, 0.14);
  --accent2:       #ff9a4d;
  --accent2-light: rgba(255, 154, 77, 0.16);
  --radius-sm:     8px;
  --radius:        14px;
  --radius-lg:     22px;
  --radius-xl:     32px;
  --shadow-sm:     0 6px 16px rgba(0,0,0,0.22);
  --shadow:        0 16px 36px rgba(0,0,0,0.28);
  --shadow-lg:     0 32px 80px rgba(0,0,0,0.38);
}

html, body { color-scheme: dark !important; }

body,
.gradio-container {
  font-family: "DM Sans", "Avenir Next", sans-serif !important;
  background:
    radial-gradient(circle at top left, rgba(61, 207, 188, 0.10), transparent 26%),
    radial-gradient(circle at top right, rgba(255, 154, 77, 0.10), transparent 22%),
    linear-gradient(180deg, #071015 0%, #09141a 55%, #0b1217 100%) !important;
  min-height: 100vh;
  color: var(--text);
}

.gradio-container {
  max-width: 100% !important;
  padding: 28px 24px 56px !important;
}

#studio-shell {
  width: min(1520px, 100%);
  margin: 0 auto;
}

.studio-bar {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 7px 14px;
  border-radius: 999px;
  border: 1px solid rgba(255,255,255,0.10);
  background: rgba(18, 30, 37, 0.9);
  color: rgba(233,247,248,0.92);
  font-size: 0.76rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  margin: 2px 0 4px;
  box-shadow: var(--shadow-sm);
}

@keyframes fade-up-card {
  from {
    opacity: 0;
    transform: translateY(10px);
  }
  to {
    opacity: 1;
    transform: translateY(0);
  }
}

/* ─── SECTION LABELS ─── */
.section-label {
  font-family: "DM Mono", monospace;
  font-size: 0.7rem;
  letter-spacing: 0.18em;
  text-transform: uppercase;
  color: #6fe0d0;
  margin-bottom: 6px;
  font-weight: 500;
}

.section-title {
  font-size: 1.35rem;
  font-weight: 700;
  line-height: 1.1;
  margin: 0 0 6px;
  color: var(--text);
  letter-spacing: -0.03em;
}

.section-copy {
  margin: 0 0 18px;
  color: var(--text2);
  font-size: 0.92rem;
  line-height: 1.6;
}

/* ─── WORKSPACE CARDS ─── */
.workspace-card {
  background: linear-gradient(180deg, rgba(20,30,37,0.98), rgba(14,22,28,0.98));
  border: 1px solid rgba(90, 122, 140, 0.22);
  border-radius: var(--radius-xl);
  box-shadow: var(--shadow);
  padding: 20px;
  position: relative;
  overflow: hidden;
  transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
  animation: fade-up-card 0.36s ease both;
}

.workspace-card::before {
  content: "";
  position: absolute;
  inset: 0 0 auto 0;
  height: 1px;
  background: linear-gradient(90deg, rgba(61, 207, 188, 0.45), rgba(255, 154, 77, 0.34));
  pointer-events: none;
}

.reference-card::before {
  background: linear-gradient(90deg, rgba(255, 154, 77, 0.44), rgba(61, 207, 188, 0.20));
}

.session-card::before {
  background: linear-gradient(90deg, rgba(61, 207, 188, 0.40), rgba(255, 255, 255, 0.06));
}

.render-card::before {
  background: linear-gradient(90deg, rgba(61, 207, 188, 0.55), rgba(61, 207, 188, 0.10));
}

.workspace-stack { gap: 16px !important; }

.layout-main > .column:nth-child(1) .workspace-card,
.layout-main > .column:nth-child(1).workspace-card {
  animation-delay: 0.03s;
}

.layout-main > .column:nth-child(2) .workspace-card,
.layout-main > .column:nth-child(2).workspace-card {
  animation-delay: 0.08s;
}

.layout-main > .column:nth-child(3) .workspace-card,
.layout-main > .column:nth-child(3).workspace-card {
  animation-delay: 0.13s;
}

.layout-main {
  align-items: start !important;
  gap: 16px !important;
}

.result-stack {
  position: sticky;
  top: 18px;
}

.workspace-card label,
.workspace-card .prose,
.workspace-card .prose p,
.workspace-card .prose li,
.workspace-card .prose strong,
.workspace-card .prose h1,
.workspace-card .prose h2,
.workspace-card .prose h3 {
  color: var(--text) !important;
}

.workspace-card:hover {
  transform: translateY(-2px);
  border-color: rgba(106, 147, 168, 0.28);
  box-shadow: 0 22px 44px rgba(0,0,0,0.34);
}

/* ─── FIELD SHELLS ─── */
.field-shell,
.slider-shell,
.accordion-shell,
.status-shell {
  background: linear-gradient(180deg, #16222b 0%, #121c24 100%);
  border: 1.5px solid #263744;
  border-radius: var(--radius);
  padding: 12px 14px;
  box-shadow: inset 0 1px 0 rgba(255,255,255,0.03), 0 10px 28px rgba(0,0,0,0.22);
  transition: border-color 0.15s, box-shadow 0.15s;
}

.field-shell:hover,
.slider-shell:hover,
.accordion-shell:hover {
  border-color: #304654;
}

.field-shell:focus-within,
.slider-shell:focus-within {
  border-color: #3dcfbc;
  box-shadow: 0 0 0 3px rgba(61,207,188,0.14), 0 10px 28px rgba(0,0,0,0.26);
}

.field-shell.tight,
.slider-shell.tight { padding: 10px 13px; }

.field-shell .block,
.slider-shell .block,
.accordion-shell .block {
  border: none !important;
  background: transparent !important;
  box-shadow: none !important;
}

.field-shell > .block,
.field-shell > div,
.slider-shell > .block,
.slider-shell > div {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
}

.field-shell .wrap,
.field-shell .stretch,
.field-shell .form,
.field-shell [data-testid],
.field-shell [class*="container"],
.field-shell [class*="wrap"],
.field-shell [class*="block"],
.slider-shell .wrap,
.slider-shell .stretch,
.slider-shell .form,
.slider-shell [data-testid],
.slider-shell [class*="container"],
.slider-shell [class*="wrap"],
.slider-shell [class*="block"] {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
}

/* ─── FIELD LABELS ─── */
.field-title {
  font-family: "DM Mono", monospace;
  font-size: 0.72rem;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: #77e4d5;
  font-weight: 700;
  margin-bottom: 5px;
  line-height: 1.2;
}

.field-hint {
  color: #90a6b4;
  font-size: 0.79rem;
  font-weight: 500;
  line-height: 1.45;
  margin-bottom: 10px;
}

/* ─── TEXT INPUTS ─── */
.field-shell input[type="text"],
.field-shell input[type="number"],
.field-shell textarea {
  width: 100% !important;
  background: linear-gradient(180deg, #0e171d 0%, #0b1318 100%) !important;
  border: 1.5px solid #2a3f4d !important;
  border-radius: 12px !important;
  color: #eef7fa !important;
  font-family: "DM Sans", sans-serif !important;
  font-size: 0.98rem !important;
  font-weight: 500 !important;
  transition: border-color 0.15s, box-shadow 0.15s !important;
  box-shadow: inset 0 1px 0 rgba(255,255,255,0.03) !important;
}

.field-shell input[type="text"]:focus,
.field-shell input[type="number"]:focus,
.field-shell textarea:focus {
  border-color: #3dcfbc !important;
  box-shadow: 0 0 0 3px rgba(61,207,188,0.14), inset 0 1px 0 rgba(255,255,255,0.03) !important;
  outline: none !important;
}

.field-shell input[type="text"],
.field-shell input[type="number"] {
  min-height: 44px !important;
  padding: 0 12px !important;
}

.field-shell textarea {
  min-height: 128px !important;
  padding: 12px !important;
  line-height: 1.6 !important;
  resize: vertical !important;
}

.single-line-field textarea {
  min-height: 48px !important;
  max-height: 48px !important;
  padding: 11px 12px !important;
  resize: none !important;
  overflow: hidden !important;
}

.single-line-field input[type="text"],
.single-line-field input[type="number"] {
  min-height: 48px !important;
}

.long-form-field textarea,
.short-text textarea {
  min-height: 92px !important;
}

.field-shell textarea::placeholder,
.field-shell input::placeholder {
  color: #738897 !important;
  opacity: 1 !important;
}

/* ─── DROPDOWNS ─── */
.field-shell button[aria-haspopup="listbox"],
.field-shell select {
  width: 100% !important;
  min-height: 48px !important;
  background: linear-gradient(180deg, #0e171d 0%, #0b1318 100%) !important;
  border: 1.5px solid #2a3f4d !important;
  border-radius: 12px !important;
  color: #eef7fa !important;
  font-family: "DM Sans", sans-serif !important;
  font-size: 0.97rem !important;
  font-weight: 600 !important;
  padding: 0 12px !important;
  cursor: pointer !important;
  transition: border-color 0.15s, box-shadow 0.15s !important;
  box-shadow: inset 0 1px 0 rgba(255,255,255,0.03) !important;
}

.field-shell button[aria-haspopup="listbox"]:hover,
.field-shell button[aria-haspopup="listbox"]:focus {
  border-color: #3dcfbc !important;
  box-shadow: 0 0 0 3px rgba(61,207,188,0.10), inset 0 1px 0 rgba(255,255,255,0.03) !important;
  outline: none !important;
}

.field-shell [role="combobox"],
.field-shell [role="textbox"] {
  background: transparent !important;
  box-shadow: none !important;
  color: #eef7fa !important;
}

.field-shell [role="combobox"] *,
.field-shell [role="textbox"] * {
  color: #eef7fa !important;
}

.field-shell svg { color: #8ea5b4 !important; opacity: 0.9; }

.field-shell ul[role="listbox"] {
  background: #111a21 !important;
  border: 1.5px solid #2b404d !important;
  border-radius: var(--radius) !important;
  box-shadow: var(--shadow-lg) !important;
  overflow: hidden !important;
}

.field-shell li[role="option"] {
  color: #eef7fa !important;
  font-size: 0.93rem !important;
  padding: 10px 14px !important;
  transition: background 0.1s !important;
}

.field-shell li[role="option"]:hover,
.field-shell li[role="option"][aria-selected="true"] {
  background: rgba(61, 207, 188, 0.14) !important;
  color: #92f1e4 !important;
}

/* ─── SLIDERS ─── */
.slider-shell input[type="range"] {
  -webkit-appearance: none !important;
  appearance: none !important;
  width: 100% !important;
  height: 4px !important;
  border-radius: 999px !important;
  background: linear-gradient(90deg, rgba(61, 207, 188, 0.65), rgba(61, 207, 188, 0.15)) !important;
  border: none !important;
  outline: none !important;
  cursor: pointer !important;
  accent-color: var(--accent) !important;
}

.slider-shell input[type="range"]::-webkit-slider-thumb {
  -webkit-appearance: none !important;
  width: 18px !important;
  height: 18px !important;
  border-radius: 50% !important;
  background: linear-gradient(180deg, #96fff0 0%, #3dcfbc 100%) !important;
  border: 2px solid #091015 !important;
  box-shadow: 0 3px 12px rgba(0,0,0,0.45), 0 0 0 3px rgba(61,207,188,0.12) !important;
  cursor: pointer !important;
  transition: transform 0.12s !important;
}

.slider-shell input[type="range"]::-webkit-slider-thumb:hover {
  transform: scale(1.14) !important;
}

.slider-shell input[type="range"]::-moz-range-thumb {
  width: 18px !important;
  height: 18px !important;
  border-radius: 50% !important;
  background: linear-gradient(180deg, #96fff0 0%, #3dcfbc 100%) !important;
  border: 2px solid #091015 !important;
  box-shadow: 0 3px 12px rgba(0,0,0,0.45), 0 0 0 3px rgba(61,207,188,0.12) !important;
  cursor: pointer !important;
}

.slider-shell .wrap { gap: 8px !important; }

.slider-shell .wrap,
.slider-shell .wrap > div,
.slider-shell .wrap > span,
.slider-shell .wrap > label {
  background: transparent !important;
  box-shadow: none !important;
}

.slider-shell input[type="number"] {
  background: linear-gradient(180deg, #0e171d 0%, #0b1318 100%) !important;
  border: 1.5px solid #2a3f4d !important;
  border-radius: 10px !important;
  color: #eef7fa !important;
  font-size: 0.88rem !important;
  font-family: "DM Mono", monospace !important;
  font-weight: 600 !important;
  padding: 4px 8px !important;
  min-width: 60px !important;
  text-align: center !important;
  box-shadow: inset 0 1px 0 rgba(255,255,255,0.03) !important;
}

/* ─── CHECKBOXES ─── */
.checkbox-row { padding: 6px 0; }

.checkbox-row .block {
  border: none !important;
  background: transparent !important;
  box-shadow: none !important;
}

.checkbox-row label {
  font-size: 0.9rem !important;
  color: #d7e2e9 !important;
  gap: 10px !important;
  cursor: pointer;
}

.checkbox-row input[type="checkbox"] {
  accent-color: var(--accent) !important;
}

.checkbox-row input[type="checkbox"] {
  width: 18px !important;
  height: 18px !important;
  border-radius: 5px !important;
  border: 1.5px solid #44606f !important;
  accent-color: var(--accent) !important;
  cursor: pointer !important;
}

/* ─── AUDIO SHELLS ─── */
.audio-stage { margin-top: 4px; }

.audio-shell {
  border-radius: var(--radius-lg);
  border: 1px solid #223441;
  background: linear-gradient(180deg, #0f171d 0%, #0a1217 100%);
  overflow: hidden;
  box-shadow: var(--shadow);
  position: relative;
  transition: border-color 0.18s ease, box-shadow 0.18s ease, transform 0.18s ease;
}

.audio-shell::after {
  content: "";
  position: absolute;
  inset: 0;
  pointer-events: none;
  background: linear-gradient(180deg, rgba(255,255,255,0.03), transparent 28%);
}

.audio-shell .field-header {
  padding: 12px 16px 8px;
  border-bottom: 1px solid rgba(255,255,255,0.05);
}
.audio-shell .field-body { padding: 0 12px 12px; }

.audio-shell:hover {
  border-color: rgba(61, 207, 188, 0.18);
  box-shadow: 0 20px 36px rgba(0,0,0,0.30);
}

.audio-shell .field-body > .block,
.audio-shell .field-body > div {
  border-radius: var(--radius) !important;
  overflow: hidden !important;
  border: 1px solid rgba(255,255,255,0.05) !important;
  background: linear-gradient(180deg, rgba(12, 21, 27, 0.96), rgba(9, 16, 21, 0.96)) !important;
}

.audio-shell .field-body audio {
  width: 100% !important;
  min-height: 38px;
  border-radius: 12px;
  background: rgba(8, 14, 18, 0.88);
  filter: saturate(1.05) contrast(1.04);
}

.audio-shell .field-body button {
  border-radius: 10px !important;
}

.audio-shell .field-body [data-testid="block-audio"] button,
.audio-shell .field-body [class*="record"] button,
.audio-shell .field-body [class*="upload"] button {
  background: linear-gradient(180deg, rgba(23, 39, 47, 0.96), rgba(16, 28, 34, 0.96)) !important;
  border: 1px solid rgba(98, 132, 149, 0.22) !important;
  color: #dff2f0 !important;
  box-shadow: 0 8px 20px rgba(0,0,0,0.20) !important;
}

.audio-shell .field-body [data-testid="block-audio"] button:hover,
.audio-shell .field-body [class*="record"] button:hover,
.audio-shell .field-body [class*="upload"] button:hover {
  border-color: rgba(61, 207, 188, 0.30) !important;
  color: #ffffff !important;
}

.audio-shell .field-body [class*="drop"],
.audio-shell .field-body [class*="upload"],
.audio-shell .field-body [class*="empty"],
.audio-shell .field-body [data-testid="block-audio"] {
  background: linear-gradient(180deg, rgba(13, 22, 28, 0.94), rgba(9, 16, 21, 0.98)) !important;
}

.audio-shell .field-body [class*="drop"] {
  border: 1px dashed rgba(61, 207, 188, 0.20) !important;
}

.compact-audio .field-header {
  padding: 10px 14px 8px;
}

.compact-audio .field-body {
  padding: 0 10px 10px;
}

.result-audio-shell {
  border-color: rgba(61, 207, 188, 0.22);
  box-shadow: 0 18px 34px rgba(0,0,0,0.30), inset 0 1px 0 rgba(255,255,255,0.03);
}

.result-audio-shell::before {
  content: "";
  position: absolute;
  inset: 0 auto auto 0;
  width: 100%;
  height: 1px;
  background: linear-gradient(90deg, rgba(61, 207, 188, 0.65), rgba(255, 154, 77, 0.42));
  pointer-events: none;
}

.audio-shell .field-title { color: #8cebdd !important; }
.audio-shell .field-hint  { color: #8fa2b0 !important; }

/* ─── STATUS BOXES ─── */
.status-shell {
  background: linear-gradient(180deg, #18232b 0%, #131d24 100%);
  border: 1.5px solid #2a3b47;
  border-radius: var(--radius);
  padding: 9px 12px;
}

.status-shell .prose,
.status-shell .prose * {
  font-size: 0.88rem !important;
  color: #9eb2bf !important;
}

.status-box {
  border: 1.5px solid rgba(61, 207, 188, 0.24);
  background: linear-gradient(180deg, rgba(61, 207, 188, 0.12) 0%, rgba(61, 207, 188, 0.08) 100%);
  border-radius: var(--radius);
  padding: 9px 12px;
}

.status-box .prose,
.status-box .prose * {
  font-size: 0.88rem !important;
  color: #d8fcf6 !important;
  font-weight: 600 !important;
}

/* ─── ACCORDION ─── */
.accordion-shell {
  background: linear-gradient(180deg, #17232c, #111a21) !important;
  border: 1.5px solid #2a3b47 !important;
  border-radius: var(--radius) !important;
  padding: 0 !important;
  overflow: hidden;
  margin-top: -2px;
}

.accordion-shell details,
.accordion-shell .label-wrap,
.accordion-shell .accordion-header {
  background: transparent !important;
}

.accordion-shell summary,
.accordion-shell .accordion-header button {
  padding: 10px 80px 10px 16px !important;
  font-weight: 600 !important;
  font-size: 0.92rem !important;
  color: #e7f1f6 !important;
  border-radius: var(--radius) !important;
  min-height: 46px !important;
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
  line-height: 1.2 !important;
  text-align: center !important;
  position: relative !important;
}

.accordion-shell summary::after,
.accordion-shell .accordion-header button::after {
  content: "";
  position: absolute;
  right: 28px;
  top: 50%;
  width: 8px;
  height: 8px;
  border-right: 2px solid #8fb1be;
  border-bottom: 2px solid #8fb1be;
  transform: translateY(-60%) rotate(45deg);
  transition: transform 0.14s ease, border-color 0.14s ease;
  pointer-events: none;
}

.accordion-shell .label-wrap,
.accordion-shell summary > span,
.accordion-shell .accordion-header button > span {
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
  line-height: 1.2 !important;
  width: 100% !important;
  text-align: center !important;
}

.accordion-shell summary svg,
.accordion-shell .accordion-header button svg {
  display: none !important;
}

.accordion-shell details[open] > summary::after,
.accordion-shell .accordion-header button[aria-expanded="true"]::after {
  transform: translateY(-35%) rotate(225deg);
}

.accordion-shell .block {
  background: transparent !important;
  box-shadow: none !important;
  border: none !important;
}

.summary-console {
  border: 1px solid rgba(61, 207, 188, 0.18);
  background:
    linear-gradient(180deg, rgba(6, 19, 25, 0.96), rgba(10, 22, 29, 0.98)) !important;
  box-shadow: inset 0 1px 0 rgba(255,255,255,0.03);
}

.summary-console .prose,
.summary-console .prose * {
  font-family: "DM Mono", monospace !important;
  font-size: 0.82rem !important;
  line-height: 1.55 !important;
  color: #cde6e2 !important;
}

.summary-console code {
  background: rgba(255,255,255,0.06) !important;
  border-radius: 6px !important;
  padding: 1px 5px !important;
}

.summary-console .prose ul {
  margin: 0 !important;
  padding-left: 1.1rem !important;
}

.summary-console .prose li + li {
  margin-top: 0.38rem !important;
}

.output-card {
  background: linear-gradient(180deg, rgba(16, 26, 31, 0.98), rgba(9, 16, 21, 0.98));
}

.output-card::before {
  background: linear-gradient(90deg, rgba(61, 207, 188, 0.55), rgba(61, 207, 188, 0.12));
}

.section-meta {
  margin-top: -2px;
}

.section-meta .prose,
.section-meta .prose * {
  font-size: 0.83rem !important;
  color: #b9cbd5 !important;
}

.console-status {
  border-color: rgba(255,255,255,0.08) !important;
  background: linear-gradient(180deg, rgba(13, 21, 27, 0.94), rgba(10, 17, 22, 0.94)) !important;
}

.console-status .prose,
.console-status .prose * {
  font-family: "DM Mono", monospace !important;
  font-size: 0.8rem !important;
  letter-spacing: 0.01em;
  color: #9cb1bd !important;
  font-weight: 500 !important;
}

::-webkit-scrollbar {
  width: 10px;
  height: 10px;
}

::-webkit-scrollbar-track {
  background: rgba(10, 18, 23, 0.92);
}

::-webkit-scrollbar-thumb {
  background: linear-gradient(180deg, rgba(61, 207, 188, 0.34), rgba(61, 207, 188, 0.18));
  border-radius: 999px;
  border: 2px solid rgba(10, 18, 23, 0.92);
}

/* ─── BUTTONS ─── */
.workspace-card button {
  min-height: 42px !important;
  font-weight: 600 !important;
  font-size: 0.92rem !important;
  border-radius: var(--radius-sm) !important;
  letter-spacing: 0.01em !important;
  transition: transform 0.12s, box-shadow 0.12s, border-color 0.12s !important;
  cursor: pointer !important;
  position: relative;
  overflow: hidden;
}

.workspace-card button:hover { transform: translateY(-1px) !important; }
.workspace-card button:active { transform: translateY(0) !important; }

.workspace-card button::after {
  content: "";
  position: absolute;
  inset: 0 auto 0 -120%;
  width: 44%;
  background: linear-gradient(90deg, transparent, rgba(255,255,255,0.16), transparent);
  transform: skewX(-18deg);
  transition: left 0.32s ease;
}

.workspace-card button:hover::after {
  left: 132%;
}

.button-inline { align-self: end; }

.button-row-tight {
  gap: 10px !important;
}

.button-inline > .block,
.button-inline > div {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
}

.action-stack { gap: 10px !important; }

#transcribe-btn {
  background: linear-gradient(135deg, #1c3640 0%, #182830 100%) !important;
  border: 1px solid rgba(132, 219, 208, 0.12) !important;
  color: #f3fbfb !important;
  box-shadow: 0 8px 22px rgba(0,0,0,0.30) !important;
}

#transcribe-btn:hover {
  box-shadow: 0 6px 20px rgba(30,58,64,0.4) !important;
}

#generate-btn {
  background: linear-gradient(135deg, #1ea08f 0%, #12786b 100%) !important;
  border: 1px solid rgba(255,255,255,0.10) !important;
  color: #fff !important;
  box-shadow: 0 10px 28px rgba(12, 106, 96, 0.32) !important;
  letter-spacing: 0.015em !important;
}

#generate-btn:hover {
  box-shadow: 0 6px 24px rgba(13,107,100,0.48) !important;
}

#preview-btn {
  background: linear-gradient(135deg, #d97c2f 0%, #a85717 100%) !important;
  border: 1px solid rgba(255,255,255,0.08) !important;
  color: #fff !important;
  box-shadow: 0 10px 24px rgba(169, 87, 23, 0.30) !important;
}

#preview-btn:hover {
  box-shadow: 0 6px 20px rgba(192,92,30,0.44) !important;
}

#reset-btn {
  background: linear-gradient(180deg, #1a2630 0%, #141e26 100%) !important;
  border: 1.5px solid #304652 !important;
  color: #d8e4eb !important;
  box-shadow: var(--shadow-sm) !important;
}

#reset-btn:hover {
  border-color: #3dcfbc !important;
  color: #8cebdd !important;
  box-shadow: 0 8px 18px rgba(0,0,0,0.24) !important;
}

/* ─── FORM GAP ─── */
.gradio-container .form { gap: 12px !important; }

footer { display: none !important; }

/* ─── RESPONSIVE ─── */
@media (max-width: 1100px) {
  .result-stack {
    position: static;
  }

  .workspace-card:hover {
    transform: none;
  }
}

@media (max-width: 900px) {
  .gradio-container { padding: 16px 12px 32px !important; }
  .workspace-card { padding: 18px; }
}
"""


def build_theme() -> gr.themes.Theme:
    return gr.themes.Soft(
        primary_hue="teal",
        secondary_hue="orange",
        neutral_hue="stone",
        font=["DM Sans", "Avenir Next", "sans-serif"],
    )


def audio_markdown(path: str) -> str:
    info = inspect_audio(path)
    return (
        f"- Path: `{info.path}`\n"
        f"- Duration: `{info.duration_seconds:.2f}s`\n"
        f"- Sample rate: `{info.sample_rate} Hz`\n"
        f"- Channels: `{info.channels}`\n"
        f"- RMS: `{info.rms_dbfs:.1f} dBFS`\n"
        f"- Peak: `{info.peak_dbfs:.1f} dBFS`"
    )


def result_markdown(result: GenerationResult) -> str:
    lines = [f"- Output: `{result.output_path}`", f"- Backend used: `{result.backend_used}`", f"- Device used: `{result.device_used}`"]
    if result.reference_path is not None:
        lines.append(f"- Reference clip used: `{result.reference_path}`")
    if result.reference_text:
        lines.append(f"- Transcript used: `{result.reference_text}`")
    if result.note:
        lines.append(f"- Note: {result.note}")
    return "\n".join(lines)


def append_token(text: str | None, token: str) -> str:
    base = (text or "").rstrip()
    if not base:
        return token
    if base.endswith((" ", "\n")):
        return f"{base}{token}"
    return f"{base} {token}"


def apply_instruct_preset(preset: str) -> str:
    return VOICE_DESIGN_PRESETS[preset]


def on_synthesis_mode_change(mode: str):
    resolved_mode = normalize_synthesis_mode(mode)
    is_design = resolved_mode == "design"
    is_clone = resolved_mode == "clone"
    generate_label = {
        "clone": "Generate Voice Clone",
        "design": "Generate Designed Voice",
        "auto": "Generate Auto Voice",
    }.get(resolved_mode, "Generate Audio")
    mode_summary = {
        "clone": "Clone mode uses the trimmed reference clip and transcript to match a speaker.",
        "design": "Design mode uses a style instruction instead of a reference clip.",
        "auto": "Auto mode generates speech without a reference clip or style instruction.",
    }.get(resolved_mode, "Select a synthesis mode.")
    session_header_html = {
        "clone": section_header("Transcript + Session", "Transcript And Runtime"),
        "design": section_header("Session", "Language And Runtime"),
        "auto": section_header("Session", "Language And Runtime"),
    }.get(resolved_mode, section_header("Session", "Language And Runtime"))
    synthesis_header_html = {
        "clone": section_header("Render", "Voice Clone"),
        "design": section_header("Render", "Voice Design"),
        "auto": section_header("Render", "Auto Voice"),
    }.get(resolved_mode, section_header("Render", "Synthesis"))
    target_placeholder = {
        "clone": "Write the sentence you want the cloned voice to speak.",
        "design": "Write the sentence you want OmniVoice to render with the designed voice.",
        "auto": "Write the sentence you want OmniVoice to speak with its default voice.",
    }.get(resolved_mode, "Write the sentence you want to synthesize.")
    transcript_message = (
        "Transcript: use the button above to fill this from the active trim."
        if is_clone
        else "Transcript is only used in clone mode."
    )
    clip_message = (
        "Status: reference audio is required in clone mode."
        if is_clone
        else "Status: reference audio is hidden in this mode."
    )
    return (
        gr.update(visible=is_clone),
        gr.update(visible=is_clone),
        gr.update(visible=is_clone),
        gr.update(visible=is_design),
        gr.update(visible=is_design),
        gr.update(value=session_header_html),
        gr.update(value=mode_summary),
        gr.update(value=synthesis_header_html),
        gr.update(placeholder=target_placeholder),
        gr.update(value=generate_label),
        transcript_message,
        clip_message,
    )


def on_reference_change(audio_path: str | None):
    if not audio_path:
        empty = "Upload or record a reference clip to begin."
        return (
            empty,
            gr.update(value=0.0, minimum=0.0, maximum=30.0),
            gr.update(value=30.0, minimum=0.0, maximum=30.0),
            None,
            "Reference clip ready for trimming once you upload audio.",
        )

    info = inspect_audio(audio_path)
    duration = max(info.duration_seconds, 0.01)
    status = (
        f"Loaded `{info.path.name}`. "
        f"Set a trim window, then preview or transcribe it."
    )
    return (
        audio_markdown(audio_path),
        gr.update(value=0.0, minimum=0.0, maximum=duration),
        gr.update(value=duration, minimum=0.0, maximum=duration),
        audio_path,
        status,
    )


def preview_trim(audio_path: str | None, trim_start: float, trim_end: float):
    if not audio_path:
        raise gr.Error("Upload or record a reference clip first.")

    prepared_path, prepared_info, was_trimmed = prepare_reference_audio(
        ref_audio=audio_path,
        start_seconds=trim_start,
        end_seconds=trim_end,
        output_stem="preview",
    )
    status = (
        f"Previewing trimmed clip `{prepared_path.name}`."
        if was_trimmed
        else "Using the full reference clip."
    )
    summary = (
        audio_markdown(str(prepared_path))
        + f"\n\n### Active Window\n- Start: `{trim_start:.2f}s`\n- End: `{trim_end:.2f}s`\n"
        + f"- Effective duration: `{prepared_info.duration_seconds:.2f}s`"
    )
    return str(prepared_path), summary, status


def use_full_clip(audio_path: str | None):
    if not audio_path:
        raise gr.Error("Upload or record a reference clip first.")

    info = inspect_audio(audio_path)
    status = f"Reset to the full reference clip `{info.path.name}`."
    return (
        gr.update(value=0.0, minimum=0.0, maximum=info.duration_seconds),
        gr.update(value=info.duration_seconds, minimum=0.0, maximum=info.duration_seconds),
        audio_path,
        audio_markdown(audio_path),
        status,
    )


def transcribe_action(
    audio_path: str | None,
    trim_start: float,
    trim_end: float,
    language: str | None,
    model_device: str,
    asr_device: str,
    asr_model: str,
):
    if not audio_path:
        raise gr.Error("Upload or record a reference clip first.")

    resolved_model_device = normalize_device_choice(model_device)
    resolved_asr_device = (
        get_default_asr_device(resolved_model_device)
        if asr_device == "auto"
        else normalize_device_choice(asr_device)
    )
    prepared_path, _, _ = prepare_reference_audio(
        ref_audio=audio_path,
        start_seconds=trim_start,
        end_seconds=trim_end,
        output_stem="transcript",
    )
    transcript = transcribe_reference(
        ref_audio=prepared_path,
        asr_model=asr_model,
        asr_device=resolved_asr_device,
        language=normalize_language(language),
    )
    status = f"Transcript ready from `{prepared_path.name}` on `{resolved_asr_device}`."
    notification_message = f"Transcription finished for {prepared_path.name}."
    return (
        transcript,
        str(prepared_path),
        audio_markdown(str(prepared_path)),
        status,
        notification_message,
    )


def generate_action(
    text: str,
    audio_path: str | None,
    trim_start: float,
    trim_end: float,
    ref_text: str | None,
    language: str | None,
    synthesis_mode: str,
    instruct: str | None,
    model_device: str,
    asr_device: str,
    asr_model: str,
    output_stem: str | None,
    num_step: int,
    guidance_scale: float,
    speed: float,
    duration: float | None,
    denoise: bool,
    preprocess_prompt: bool,
    postprocess_output: bool,
):
    resolved_mode = normalize_synthesis_mode(synthesis_mode)
    if resolved_mode == "clone" and not audio_path:
        raise gr.Error("Upload or record a reference clip first.")
    if not text or not text.strip():
        raise gr.Error("Enter the target text you want to synthesize.")

    prepared_path: str | None = None
    active_reference_output = audio_path
    clip_details_output = (
        audio_markdown(audio_path) if audio_path else "Reference audio is optional in this mode."
    )
    if resolved_mode == "clone":
        prepared_path_obj, _, _ = prepare_reference_audio(
            ref_audio=audio_path,
            start_seconds=trim_start,
            end_seconds=trim_end,
            output_stem=output_stem or "reference",
        )
        prepared_path = str(prepared_path_obj)
        active_reference_output = prepared_path
        clip_details_output = audio_markdown(prepared_path)

    result = generate_voice_clone(
        text=text,
        ref_audio=prepared_path,
        ref_text=ref_text,
        language=language,
        device=model_device,
        asr_device=asr_device,
        asr_model=asr_model,
        output_stem=output_stem,
        speed=speed,
        duration=duration,
        num_step=int(num_step),
        guidance_scale=float(guidance_scale),
        denoise=denoise,
        preprocess_prompt=preprocess_prompt,
        postprocess_output=postprocess_output,
        synthesis_mode=resolved_mode,
        instruct=instruct,
    )
    status = f"Generated `{result.output_path.name}` using `{result.device_used}`."
    notification_message = f"Voice generation finished: {result.output_path.name}."
    return (
        str(result.output_path),
        active_reference_output,
        clip_details_output,
        result.reference_text,
        result_markdown(result),
        status,
        notification_message,
    )


def build_app() -> gr.Blocks:
    with gr.Blocks(
        title="Voice Clone Studio",
        fill_width=True,
    ) as demo:
        with gr.Column(elem_id="studio-shell", elem_classes=["workspace-stack"]):
            with gr.Row(equal_height=False, elem_classes=["layout-main"]):
                with gr.Column(scale=4, elem_classes=["workspace-card", "workspace-stack", "reference-card"]) as reference_column:
                    gr.HTML(
                        """
<div class="section-label">Reference Lab</div>
<h2 class="section-title">Reference Clip</h2>
"""
                    )
                    with gr.Group(elem_classes=["audio-stage", "audio-shell"]):
                        gr.HTML(
                            f'<div class="field-header">{field_header("Reference Audio", "Upload or record a source clip.")}</div>'
                        )
                        with gr.Group(elem_classes=["field-body"]):
                            ref_audio = gr.Audio(
                                sources=["upload", "microphone"],
                                type="filepath",
                                editable=True,
                                show_label=False,
                                container=False,
                                waveform_options=gr.WaveformOptions(
                                    waveform_color="#c46b2d",
                                    waveform_progress_color="#0f766e",
                                    trim_region_color="rgba(15, 118, 110, 0.22)",
                                    sample_rate=24000,
                                ),
                            )
                    with gr.Accordion(
                        "Clip Details",
                        open=False,
                        elem_classes=["accordion-shell"],
                    ):
                        clip_summary = gr.Markdown(
                            "Upload or record a reference clip to begin."
                        )
                    with gr.Row():
                        with gr.Group(elem_classes=["slider-shell", "tight"]):
                            gr.HTML(field_header("Trim Start", "Seconds"))
                            trim_start = gr.Slider(
                                minimum=0.0,
                                maximum=30.0,
                                value=0.0,
                                step=0.05,
                                show_label=False,
                                container=False,
                            )
                        with gr.Group(elem_classes=["slider-shell", "tight"]):
                            gr.HTML(field_header("Trim End", "Seconds"))
                            trim_end = gr.Slider(
                                minimum=0.0,
                                maximum=30.0,
                                value=30.0,
                                step=0.05,
                                show_label=False,
                                container=False,
                            )
                    with gr.Row():
                        preview_btn = gr.Button(
                            "Preview Active Trim",
                            variant="secondary",
                            size="lg",
                            elem_id="preview-btn",
                            elem_classes=["button-inline"],
                        )
                        reset_btn = gr.Button(
                            "Reset To Full Clip",
                            variant="secondary",
                            size="lg",
                            elem_id="reset-btn",
                            elem_classes=["button-inline"],
                        )
                    with gr.Group(elem_classes=["audio-stage", "audio-shell", "compact-audio"]):
                        gr.HTML(
                            f'<div class="field-header">{field_header("Active Reference Clip", "This is the exact clip used for transcription and generation.")}</div>'
                        )
                        with gr.Group(elem_classes=["field-body"]):
                            active_clip = gr.Audio(
                                type="filepath",
                                interactive=False,
                                show_label=False,
                                container=False,
                                waveform_options=gr.WaveformOptions(
                                    waveform_color="#0f766e",
                                    waveform_progress_color="#c46b2d",
                                    sample_rate=24000,
                                ),
                            )
                    clip_status = gr.Markdown(
                        "Status: waiting for a reference clip.",
                        elem_classes=["status-box", "status-shell"],
                    )

                with gr.Column(scale=4, elem_classes=["workspace-card", "workspace-stack", "session-card"]):
                    session_header_component = gr.HTML(
                        section_header("Transcript + Session", "Transcript And Runtime")
                    )
                    with gr.Row():
                        with gr.Group(elem_classes=["field-shell", "tight", "single-line-field"]):
                            gr.HTML(field_header("Mode"))
                            synthesis_mode = gr.Dropdown(
                                choices=SYNTHESIS_MODE_CHOICES,
                                value="clone",
                                show_label=False,
                                container=False,
                            )
                        with gr.Group(elem_classes=["field-shell", "tight", "single-line-field"]):
                            gr.HTML(field_header("Language"))
                            language = gr.Dropdown(
                                choices=LANGUAGE_CHOICES,
                                value="Auto",
                                allow_custom_value=True,
                                show_label=False,
                                container=False,
                            )
                        with gr.Group(elem_classes=["field-shell", "tight", "single-line-field"]):
                            gr.HTML(field_header("Output Name"))
                            output_stem = gr.Textbox(
                                placeholder="uzbek-voice-clone",
                                show_label=False,
                                container=False,
                            )
                    mode_summary = gr.Markdown(
                        "Clone mode uses the trimmed reference clip and transcript to match a speaker.",
                        elem_classes=["status-shell", "section-meta"],
                    )
                    with gr.Row(elem_classes=["clone-only-shell"]) as clone_runtime_group:
                        with gr.Group(elem_classes=["field-shell", "tight", "single-line-field"]):
                            gr.HTML(field_header("Generation Device"))
                            model_device = gr.Dropdown(
                                choices=DEVICE_CHOICES,
                                value="auto",
                                show_label=False,
                                container=False,
                            )
                        with gr.Group(elem_classes=["field-shell", "tight", "single-line-field"]):
                            gr.HTML(field_header("ASR Device"))
                            asr_device = gr.Dropdown(
                                choices=DEVICE_CHOICES,
                                value="auto",
                                show_label=False,
                                container=False,
                            )
                        with gr.Group(elem_classes=["field-shell", "tight", "single-line-field"]):
                            gr.HTML(
                                field_header(
                                    "ASR Model",
                                    "Select the recognizer for auto transcript.",
                                )
                            )
                            asr_model = gr.Dropdown(
                                choices=ASR_MODEL_CHOICES,
                                value=ASR_MODEL_CHOICES[0],
                                show_label=False,
                                container=False,
                            )
                    with gr.Column(elem_classes=["workspace-stack"], visible=True) as clone_transcript_group:
                        with gr.Group(elem_classes=["field-shell", "long-form-field"]):
                            gr.HTML(field_header("Reference Transcript"))
                            ref_text = gr.Textbox(
                                lines=5,
                                placeholder="Paste the exact words spoken in the active clip for the best cloning quality.",
                                show_label=False,
                                container=False,
                                elem_classes=["short-text"],
                            )
                        transcribe_btn = gr.Button(
                            "Transcribe Active Trim",
                            variant="secondary",
                            size="lg",
                            elem_id="transcribe-btn",
                            elem_classes=["button-inline"],
                        )
                    transcript_status = gr.Markdown(
                        "Transcript: use the button above to fill this from the active trim.",
                        elem_classes=["status-box", "status-shell"],
                    )

                with gr.Column(scale=4, elem_classes=["workspace-stack", "result-stack"]):
                    with gr.Column(elem_classes=["workspace-card", "workspace-stack", "render-card"]):
                            synthesis_header_component = gr.HTML(
                                section_header("Render", "Voice Clone")
                            )
                            with gr.Group(elem_classes=["field-shell", "long-form-field"]):
                                gr.HTML(field_header("Target Text"))
                                target_text = gr.Textbox(
                                    lines=8,
                                    placeholder="Write the sentence you want the cloned voice to speak.",
                                    show_label=False,
                                    container=False,
                                )
                            with gr.Row(elem_classes=["button-row-tight"]):
                                laughter_btn = gr.Button(
                                    "Insert [laughter]",
                                    variant="secondary",
                                    size="sm",
                                    elem_classes=["button-inline"],
                                )
                            with gr.Group(
                                elem_classes=["field-shell", "long-form-field"],
                                visible=False,
                            ) as instruct_group:
                                gr.HTML(field_header("Style Instruction", "Comma-separated attributes for voice design, e.g. `female, low pitch, british accent`."))
                                instruct = gr.Textbox(
                                    lines=3,
                                    placeholder="female, low pitch, british accent",
                                    show_label=False,
                                    container=False,
                                )
                            with gr.Row(visible=False, elem_classes=["button-row-tight"]) as instruct_preset_row:
                                preset_warm_female = gr.Button("Warm Female", variant="secondary", size="sm", elem_classes=["button-inline"])
                                preset_low_male = gr.Button("Low Male", variant="secondary", size="sm", elem_classes=["button-inline"])
                                preset_whisper = gr.Button("Whisper", variant="secondary", size="sm", elem_classes=["button-inline"])

                            with gr.Accordion(
                                "Advanced Controls",
                                open=False,
                                elem_classes=["accordion-shell"],
                            ):
                                with gr.Row():
                                    with gr.Group(elem_classes=["slider-shell"]):
                                        gr.HTML(field_header("Decoding Steps"))
                                        num_step = gr.Slider(
                                            minimum=8,
                                            maximum=48,
                                            value=32,
                                            step=1,
                                            show_label=False,
                                            container=False,
                                        )
                                    with gr.Group(elem_classes=["slider-shell"]):
                                        gr.HTML(field_header("Guidance Scale"))
                                        guidance_scale = gr.Slider(
                                            minimum=0.0,
                                            maximum=4.0,
                                            value=2.0,
                                            step=0.1,
                                            show_label=False,
                                            container=False,
                                        )
                                with gr.Row():
                                    with gr.Group(elem_classes=["slider-shell"]):
                                        gr.HTML(field_header("Speech Speed"))
                                        speed = gr.Slider(
                                            minimum=0.7,
                                            maximum=1.4,
                                            value=1.0,
                                            step=0.05,
                                            show_label=False,
                                            container=False,
                                        )
                                    with gr.Group(elem_classes=["field-shell", "single-line-field"]):
                                        gr.HTML(field_header("Fixed Duration", "Optional seconds"))
                                        duration = gr.Number(
                                            value=None,
                                            precision=2,
                                            minimum=0,
                                            placeholder="Optional seconds",
                                            show_label=False,
                                            container=False,
                                        )
                                with gr.Row():
                                    with gr.Group(elem_classes=["checkbox-row"]):
                                        denoise = gr.Checkbox(value=True, label="Denoise Prompt")
                                    with gr.Group(elem_classes=["checkbox-row"]):
                                        preprocess_prompt = gr.Checkbox(
                                            value=True,
                                            label="Preprocess Reference Audio",
                                        )
                                    with gr.Group(elem_classes=["checkbox-row"]):
                                        postprocess_output = gr.Checkbox(
                                            value=True,
                                            label="Postprocess Output",
                                        )

                            generate_btn = gr.Button(
                                "Generate Voice Clone",
                                variant="primary",
                                size="lg",
                                elem_id="generate-btn",
                                elem_classes=["primary-action"],
                            )

                    with gr.Column(elem_classes=["workspace-card", "workspace-stack", "compact-card", "output-card"]):
                        gr.HTML(
                            """
<div class="section-label">Output</div>
<h2 class="section-title">Result</h2>
"""
                        )
                        with gr.Group(elem_classes=["audio-stage", "audio-shell", "compact-audio", "result-audio-shell"]):
                            gr.HTML(
                                f'<div class="field-header">{field_header("Generated Output", "Listen here after each generation run.")}</div>'
                            )
                            with gr.Group(elem_classes=["field-body"]):
                                output_audio = gr.Audio(
                                    type="filepath",
                                    interactive=False,
                                    show_label=False,
                                    container=False,
                                    waveform_options=gr.WaveformOptions(
                                        waveform_color="#0f766e",
                                        waveform_progress_color="#c46b2d",
                                        sample_rate=24000,
                                    ),
                                )
                        with gr.Accordion(
                            "Generation Summary",
                            open=False,
                            elem_classes=["accordion-shell", "summary-console"],
                        ):
                            result_summary = gr.Markdown(
                                "Your generated output summary will appear here.",
                                elem_classes=["status-shell"],
                            )
                        run_status = gr.Markdown(
                            f"Environment: best detected device is `{get_best_device()}`.",
                            elem_classes=["status-shell", "console-status"],
                        )
            notification_event = gr.Textbox(
                value="",
                visible=False,
                container=False,
                show_label=False,
            )

        ref_audio.change(
            on_reference_change,
            inputs=[ref_audio],
            outputs=[clip_summary, trim_start, trim_end, active_clip, clip_status],
        )
        preview_btn.click(
            preview_trim,
            inputs=[ref_audio, trim_start, trim_end],
            outputs=[active_clip, clip_summary, clip_status],
            js="""(audioPath, trimStart, trimEnd) => {
                if (window.voiceCloneStudio) {
                    return window.voiceCloneStudio.normalizePreviewInputs(audioPath, trimStart, trimEnd);
                }
                return [audioPath, trimStart, trimEnd];
            }""",
        )
        reset_btn.click(
            use_full_clip,
            inputs=[ref_audio],
            outputs=[trim_start, trim_end, active_clip, clip_summary, clip_status],
        )
        transcribe_btn.click(
            transcribe_action,
            inputs=[
                ref_audio,
                trim_start,
                trim_end,
                language,
                model_device,
                asr_device,
                asr_model,
            ],
            outputs=[ref_text, active_clip, clip_summary, transcript_status, notification_event],
            js="""async (audioPath, trimStart, trimEnd, language, modelDevice, asrDevice, asrModel) => {
                if (window.voiceCloneStudio) {
                    return await window.voiceCloneStudio.normalizeTranscribeInputs(
                        audioPath,
                        trimStart,
                        trimEnd,
                        language,
                        modelDevice,
                        asrDevice,
                        asrModel,
                    );
                }
                return [audioPath, trimStart, trimEnd, language, modelDevice, asrDevice, asrModel];
            }""",
        )
        synthesis_mode.change(
            on_synthesis_mode_change,
            inputs=[synthesis_mode],
            outputs=[
                reference_column,
                clone_runtime_group,
                clone_transcript_group,
                instruct_group,
                instruct_preset_row,
                session_header_component,
                mode_summary,
                synthesis_header_component,
                target_text,
                generate_btn,
                transcript_status,
                clip_status,
            ],
        )
        laughter_btn.click(
            append_token,
            inputs=[target_text, gr.State("[laughter]")],
            outputs=[target_text],
        )
        preset_warm_female.click(
            apply_instruct_preset,
            inputs=[gr.State("Warm Female")],
            outputs=[instruct],
        )
        preset_low_male.click(
            apply_instruct_preset,
            inputs=[gr.State("Low Male")],
            outputs=[instruct],
        )
        preset_whisper.click(
            apply_instruct_preset,
            inputs=[gr.State("Whisper")],
            outputs=[instruct],
        )
        generate_btn.click(
            generate_action,
            inputs=[
                target_text,
                ref_audio,
                trim_start,
                trim_end,
                ref_text,
                language,
                synthesis_mode,
                instruct,
                model_device,
                asr_device,
                asr_model,
                output_stem,
                num_step,
                guidance_scale,
                speed,
                duration,
                denoise,
                preprocess_prompt,
                postprocess_output,
            ],
            outputs=[
                output_audio,
                active_clip,
                clip_summary,
                ref_text,
                result_summary,
                run_status,
                notification_event,
            ],
            js="""async (
                text,
                audioPath,
                trimStart,
                trimEnd,
                refText,
                language,
                synthesisMode,
                instruct,
                modelDevice,
                asrDevice,
                asrModel,
                outputStem,
                numStep,
                guidanceScale,
                speed,
                duration,
                denoise,
                preprocessPrompt,
                postprocessOutput
            ) => {
                if (window.voiceCloneStudio) {
                    return await window.voiceCloneStudio.normalizeGenerateInputs(
                        text,
                        audioPath,
                        trimStart,
                        trimEnd,
                        refText,
                        language,
                        synthesisMode,
                        instruct,
                        modelDevice,
                        asrDevice,
                        asrModel,
                        outputStem,
                        numStep,
                        guidanceScale,
                        speed,
                        duration,
                        denoise,
                        preprocessPrompt,
                        postprocessOutput,
                    );
                }
                return [
                    text,
                    audioPath,
                    trimStart,
                    trimEnd,
                    refText,
                    language,
                    synthesisMode,
                    instruct,
                    modelDevice,
                    asrDevice,
                    asrModel,
                    outputStem,
                    numStep,
                    guidanceScale,
                    speed,
                    duration,
                    denoise,
                    preprocessPrompt,
                    postprocessOutput,
                ];
            }""",
        )
        notification_event.change(
            None,
            [notification_event],
            None,
            js="""async (message) => {
                if (window.voiceCloneStudio) {
                    return await window.voiceCloneStudio.maybeNotify(message);
                }
                return [];
            }""",
            queue=False,
            show_progress="hidden",
        )

    return demo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the Voice Clone Studio GUI.")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface.")
    parser.add_argument("--port", type=int, default=7860, help="Port to bind.")
    parser.add_argument(
        "--share",
        action="store_true",
        default=False,
        help="Create a public Gradio share link.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    app = build_app()
    app.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        theme=build_theme(),
        css=APP_CSS,
        head=NOTIFICATION_HEAD,
    )


if __name__ == "__main__":
    main()

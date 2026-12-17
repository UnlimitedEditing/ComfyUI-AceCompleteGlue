"""ACE-Step 1.5 `complete` task (vocal -> arrangement) on core ComfyUI, plus a mix node that keeps the original vocal.

Core ComfyUI has no `complete` task: with no reference audio it feeds silence as the source context, and with a
reference it switches to cover mode (source re-tokenised). The upstream task (ACE-Step 1.5 handler/conditioning_*)
is: source context = VAE latent of the input track, chunk mask all ones, timbre = silence, is_covers False, text
prompt "# Instruction / # Caption / # Metas". This node reproduces that by handing the input latent to
prepare_condition as precomputed LM hints (with is_covers True), which makes it the source context unchanged.
"""
import math

import torch
import torchaudio.functional as AF

SR = 48000
LATENT_HOP = 1920
TRACKS = ["woodwinds", "brass", "fx", "synth", "strings", "percussion", "keyboard", "guitar", "bass", "drums",
          "backing_vocals", "vocals"]


def _wave(audio):
    """AUDIO -> (2, samples) float at 48 kHz."""
    w = audio["waveform"][0].float().cpu()
    if w.shape[0] == 1:
        w = w.repeat(2, 1)
    w = w[:2]
    if audio["sample_rate"] != SR:
        w = AF.resample(w, audio["sample_rate"], SR)
    return w


def _audio(w):
    return {"waveform": w.unsqueeze(0), "sample_rate": SR}


def _db(x):
    return 10.0 ** (x / 20.0)


def _active_rms(w):
    """RMS over 50 ms blocks that are within 35 dB of the loudest block (ignores the gaps between phrases)."""
    mono = w.mean(0)
    block = SR // 20
    if mono.numel() < block:
        return float(mono.pow(2).mean().sqrt())
    power = mono[: mono.numel() // block * block].reshape(-1, block).pow(2).mean(1)
    active = power[power > power.max() * _db(-35) ** 2]
    return float(active.mean().sqrt()) if active.numel() else 0.0


class AceCompleteVocalPrep:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "audio": ("AUDIO",),
            "max_seconds": ("INT", {"default": 60, "min": 5, "max": 180}),
        }}

    RETURN_TYPES = ("AUDIO",)
    FUNCTION = "prep"
    CATEGORY = "audio/ace-complete"

    def prep(self, audio, max_seconds):
        w = _wave(audio)[:, : max_seconds * SR]
        peak = float(w.abs().max()) if w.numel() else 0.0
        if w.shape[1] < SR or peak < 1e-4:
            raise ValueError("The vocal clip is silent or shorter than 1 second.")
        w = w * (_db(-1.0) / peak)
        # whole latent frames, so the backing lines up with the vocal sample for sample
        w = torch.nn.functional.pad(w, (0, -w.shape[1] % LATENT_HOP))
        return (_audio(w),)


class AceStepCompleteTask:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "clip": ("CLIP",),
            "vocal_latent": ("LATENT",),
            "caption": ("STRING", {"multiline": True, "default": "warm acoustic pop band backing"}),
            "tracks": ("STRING", {"default": "drums+bass+guitar+keyboard"}),
            "bpm": ("INT", {"default": 0, "min": 0, "max": 300}),
            "keyscale": ("STRING", {"default": "auto"}),
        }}

    RETURN_TYPES = ("MODEL", "CONDITIONING", "LATENT")
    FUNCTION = "build"
    CATEGORY = "audio/ace-complete"

    def build(self, model, clip, vocal_latent, caption, tracks, bpm, keyscale):
        src = vocal_latent["samples"]  # (1, 64, T)
        names = [t.strip().lower() for t in tracks.replace(",", "+").split("+") if t.strip()]
        bad = [t for t in names if t not in TRACKS]
        if bad:
            raise ValueError(f"Unknown track(s) {bad}. Use any of: {', '.join(TRACKS)}")
        instruction = (f"Complete the input track with {' | '.join(t.upper() for t in names)}:"
                       if names else "Complete the input track:")
        seconds = math.ceil(src.shape[-1] * LATENT_HOP / SR)
        key = keyscale.strip()
        metas = "\n".join([
            f"- bpm: {bpm if bpm > 0 else 'N/A'}",
            "- timesignature: 4",
            f"- keyscale: {key if key and key.lower() != 'auto' else 'N/A'}",
            f"- duration: {seconds} seconds",
        ])
        text = f"# Instruction\n{instruction}\n\n# Caption\n{caption.strip()}\n\n# Metas\n{metas}<|endoftext|>\n"
        lyrics = "# Languages\nen\n\n# Lyric\n[Instrumental]<|endoftext|>"

        tokens = clip.tokenize(caption, lyrics="", duration=seconds, generate_audio_codes=False)
        tok = clip.tokenizer.qwen3_06b
        tokens["qwen3_06b"] = tok.tokenize_with_weights(text, False, disable_weights=True)
        tokens["lyrics"] = tok.tokenize_with_weights(lyrics, False, disable_weights=True)
        conditioning = clip.encode_from_tokens_scheduled(tokens)

        patched = model.clone()
        original = patched.get_model_object("diffusion_model.prepare_condition")

        def prepare_condition(*args, **kwargs):
            args = list(args)
            noisy = args[6]  # (batch, T, 64): x stands in for src_latents in core's forward()
            hints = src.movedim(-1, -2).to(noisy.device, noisy.dtype)
            if hints.shape[1] != noisy.shape[1]:
                raise ValueError(f"vocal latent has {hints.shape[1]} frames, sampling latent {noisy.shape[1]}")
            args[8] = True  # is_covers: take the hints as source context
            kwargs["precomputed_lm_hints_25Hz"] = hints.expand(noisy.shape[0], -1, -1)
            kwargs["audio_codes"] = None
            return original(*args, **kwargs)

        patched.add_object_patch("diffusion_model.prepare_condition", prepare_condition)
        empty = {"samples": torch.zeros_like(src), "type": "audio"}
        return (patched, conditioning, empty)


class AceVocalBackingMix:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "vocal": ("AUDIO",),
            "backing": ("AUDIO",),
            "backing_db": ("INT", {"default": -4, "min": -24, "max": 12}),
            "vocal_reverb": ("INT", {"default": 15, "min": 0, "max": 100}),
        }}

    RETURN_TYPES = ("AUDIO", "AUDIO")
    RETURN_NAMES = ("mix", "backing")
    FUNCTION = "mix"
    CATEGORY = "audio/ace-complete"

    def mix(self, vocal, backing, backing_db, vocal_reverb):
        v = _wave(vocal)
        b = _wave(backing)
        n = v.shape[1]
        b = torch.nn.functional.pad(b[:, :n], (0, max(0, n - b.shape[1])))

        level = _active_rms(b)
        if level > 1e-5:
            b = b * (_active_rms(v) / level * _db(backing_db))

        wet = v
        if vocal_reverb > 0:
            # synthetic room: decaying noise, different per channel; the dry vocal is left untouched underneath
            gen = torch.Generator().manual_seed(0)
            length = int(SR * 1.2)
            t = torch.arange(length) / SR
            ir = torch.randn(2, length, generator=gen) * torch.exp(-t * 6.0)
            ir[:, : int(SR * 0.02)] = 0.0
            ir = ir / ir.pow(2).sum(1, keepdim=True).sqrt()
            tail = AF.fftconvolve(v, ir)[:, :n]
            tail = AF.highpass_biquad(tail, SR, 180.0)
            wet = v + tail * (vocal_reverb / 100.0 * 0.6)

        out = wet + b
        peak = float(out.abs().max())
        gain = min(1.0, _db(-1.0) / peak) if peak > 0 else 1.0
        return (_audio(out * gain), _audio(b * gain))


NODE_CLASS_MAPPINGS = {
    "AceCompleteVocalPrep": AceCompleteVocalPrep,
    "AceStepCompleteTask": AceStepCompleteTask,
    "AceVocalBackingMix": AceVocalBackingMix,
}

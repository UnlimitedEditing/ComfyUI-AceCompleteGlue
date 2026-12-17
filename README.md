# ComfyUI-AceCompleteGlue

Small glue nodes for ACE-Step 1.5 `complete` (sung vocal -> band arrangement) on core ComfyUI. No extra pip packages.

- `AceCompleteVocalPrep`: 48 kHz stereo, peak-normalised, trimmed to whole latent frames.
- `AceStepCompleteTask`: builds the `complete` conditioning and patches the model so the vocal latent is the source
  context. Use with a base or XL base checkpoint (not turbo or SFT).
- `AceVocalBackingMix`: lays the original vocal over the generated backing. The vocal is only gain-scaled, with an
  optional reverb tail added on top.

MIT licence.

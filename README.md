# Runpod DeepFilterNet — Denoise · Dereverb · Level-Norm · VAD

Serverless **speech-enhancement** worker for RunPod, built on
[**DeepFilterNet3**](https://github.com/Rikorose/DeepFilterNet) — a real-time
deep-learning noise suppressor that consistently tops the
DNS-Challenge / VCTK / VoiceBank-DEMAND benchmarks while running CPU-fast.

This is the **upstream cleanup stage** for the rest of your audio pipeline.
Drop a noisy phone call, a windy outdoor interview, a hum-saturated podcast,
or a low-bitrate voicemail in — get a clean, broadcast-normalized waveform
out, ready to feed into [Whisper](../runpod-whisper/) for STT or
[pyannote](../runpod-diarize/) for diarization.

## Why DeepFilterNet over classical noise reduction?

| Approach                                    | Quality on speech | Latency        | Handles non-stationary noise (typing, sirens, wind) |
|--------------------------------------------|-------------------|----------------|-----------------------------------------------------|
| `noisereduce` / `librosa` spectral gating  | Decent for hiss   | Fast           | No — leaves a "watery" artifact                     |
| RNNoise (browser-grade)                    | Good              | Real-time      | Partial                                             |
| **DeepFilterNet3**                          | **Best in class** | **Real-time**  | **Yes**                                              |
| Speech-enhancement transformers (Demucs-v4 voice, FullSubNet) | Marginally better | Slower | Yes |

DeepFilterNet uses a per-frame ERB filter bank + a deep complex filtering
network — it can attenuate **non-stationary** noise (a printer in the
background, a chair scrape) without smearing the speech onset, something
spectral gating cannot do.

## Models

| Model            | Year | Native rate | Notes                                              |
|------------------|------|------------|---------------------------------------------------|
| DeepFilterNet    | 2022 | 48 kHz     | Original; smaller params, lower SI-SDR             |
| DeepFilterNet2   | 2022 | 48 kHz     | +SI-SDR over DFN, slightly larger                   |
| **DeepFilterNet3** (default) | 2023 | 48 kHz | SOTA SI-SDR; adds **post-filter attenuation knob** (`atten_lim_db`) and the cleanest dereverb tilt |

All three are mono-only at 48 kHz natively. The handler **auto-resamples**
any input rate / channel count down to 48 kHz mono before enhancement and
reports the original `sample_rate` + `channels` in the response.

License: code is MIT, weights are MIT (commercial use OK — unlike Demucs).

## Tasks

The handler composes any subset of these (`tasks` array, default
`["denoise"]`):

| Task                     | What it does                                                                 |
|--------------------------|------------------------------------------------------------------------------|
| `denoise`                | Run DFN on the audio. Output is the enhanced waveform.                      |
| `dereverb`               | DFN3 post-filter biases attenuation toward late reverberation tails.        |
| `level_norm`             | Normalize integrated loudness to `target_lufs` (BS.1770 via pyloudnorm) + peak-limit. |
| `vad`                    | Run [webrtcvad](https://github.com/wiseman/py-webrtcvad) on the cleaned audio and return a list of `{start, end}` speech intervals. |
| `denoise_and_normalize`  | Shortcut: denoise → then level_norm.                                         |

You can also combine them explicitly:
`"tasks": ["denoise", "level_norm", "vad"]`.

## Input

The handler accepts the same input shape as `runpod-whisper`:

```jsonc
{
  "input": {
    // pick one or more of the four ways to supply audio:
    "audio_url": "https://...flac",
    "audio_b64": "<base64 or data:audio/...;base64,...>",
    "audio_urls": ["https://...wav", "..."],
    "audios": [
      {"type": "url", "data": "https://..."},
      {"type": "b64", "data": "<base64>"}
    ],

    // task selection
    "tasks": ["denoise_and_normalize"],

    // model knobs
    "model": "DeepFilterNet3",            // or DeepFilterNet, DeepFilterNet2
    "attenuation_db": null,                // null = full denoise; 8–12 leaves room ambience

    // normalization knobs
    "target_lufs": -23.0,                  // -23 = EBU R128 broadcast, -16 = podcast loud, -14 = streaming

    // VAD knobs
    "vad_aggressiveness": 2,               // 0–3 (3 = filter most aggressively)
    "vad_frame_ms": 30,                    // 10 / 20 / 30 only

    // output knobs
    "output_format": "wav",                // wav | mp3 | flac
    "output_sample_rate": 48000,           // DFN native; 16000 also common for STT
    "output_channels": 1,                  // DFN is mono native; 2 duplicates

    "max_inputs": 16
  }
}
```

## Output

Top-level:

```jsonc
{
  "results": [ /* one entry per audio input */ ],
  "tasks":      ["denoise"],
  "model":      "DeepFilterNet3",
  "attenuation_db": null,
  "target_lufs":    -23.0,
  "output_format":  "wav",
  "output_sample_rate": 48000,
  "output_channels":    1,
  "vad_aggressiveness": 2,
  "vad_frame_ms":       30,
  "item_count":         1,
  "elapsed_seconds":    1.732
}
```

Each `results[i]`:

```jsonc
{
  "input": { "kind": "audio_url", "label": "https://..." },

  "audio_b64": "FAKE_WAV...",            // base64 of the enhanced audio
  "format":    "wav",
  "sample_rate": 48000,
  "channels":   1,

  "original_sample_rate": 16000,         // before resample
  "original_channels":    2,             // before mono-mix
  "duration_sec":         11.45,

  "model": "DeepFilterNet3",
  "tasks_applied": ["denoise", "level_norm"],

  "lufs":    -23.02,                     // integrated loudness (final)
  "peak_db": -1.0,
  "normalize": {                          // present when level_norm ran
    "method": "lufs",
    "input_lufs": -31.7,
    "gain_db":     8.68,
    "target_lufs": -23.0,
    "peak_limited": true,
    "output_peak_db": -1.0
  },

  "vad_intervals": [                     // present when 'vad' is in tasks
    {"start": 0.30, "end": 1.20},
    {"start": 2.10, "end": 4.55}
  ],

  "load_seconds":      0.12,
  "denoise_seconds":   0.21,
  "normalize_seconds": 0.04,
  "vad_seconds":       0.02,

  "notes": [ ... ]                        // optional: any non-fatal warnings
}
```

If an item fails, only that item's slot gets an `error` field — the rest of
the batch still completes.

## Example payloads

### 1. Simple denoise (default)

```json
{
  "input": {
    "audio_url": "https://example.com/noisy-call.wav"
  }
}
```

### 2. Denoise + LUFS normalize for podcast distribution

```json
{
  "input": {
    "audio_url": "https://example.com/raw-podcast.flac",
    "tasks": ["denoise_and_normalize"],
    "target_lufs": -16.0,
    "output_format": "mp3"
  }
}
```

### 3. Dereverb a Zoom recording

```json
{
  "input": {
    "audio_url": "https://example.com/zoom-meeting.wav",
    "tasks": ["dereverb", "level_norm"],
    "model": "DeepFilterNet3",
    "target_lufs": -23.0
  }
}
```

### 4. Get VAD intervals only (don't return audio)

```json
{
  "input": {
    "audio_url": "https://example.com/long-interview.flac",
    "tasks": ["vad"],
    "vad_aggressiveness": 3
  }
}
```

(Audio still comes back base64'd — pass `"tasks": ["vad"]` if you also want
denoise off; the model still sees the file because we measure loudness.)

### 5. Partial-attenuation denoise (preserves room ambience)

```json
{
  "input": {
    "audio_url": "https://example.com/concert-hall-speech.wav",
    "tasks": ["denoise"],
    "attenuation_db": 12
  }
}
```

`attenuation_db=12` caps DFN's noise reduction at -12 dB — voice
intelligibility goes up but the room "feel" is preserved. Use `null`/omit
for full suppression.

### 6. Batch of mixed inputs (URL + base64)

```json
{
  "input": {
    "audios": [
      {"type": "url", "data": "https://example.com/clip1.flac"},
      {"type": "url", "data": "https://example.com/clip2.flac"},
      {"type": "b64", "data": "data:audio/wav;base64,UklGR..."}
    ],
    "tasks": ["denoise_and_normalize"],
    "target_lufs": -23.0
  }
}
```

### 7. Chained — denoise + dereverb + normalize + VAD in one call

```json
{
  "input": {
    "audio_url": "https://example.com/awful-room-recording.wav",
    "tasks": ["denoise", "dereverb", "level_norm", "vad"],
    "target_lufs": -23.0,
    "vad_aggressiveness": 2
  }
}
```

This is the typical pre-Whisper / pre-pyannote sanitization pass.

## Comparison vs. raw librosa noise reduction

| Source                       | DeepFilterNet3 output | librosa `noisereduce` output |
|------------------------------|----------------------|------------------------------|
| Hum-saturated voicemail      | Clean, slightly dry  | Significant musical noise    |
| Outdoor wind                 | Voice preserved      | Wind suppressed, voice muddy |
| Background keyboard typing   | **Clicks gone**      | Clicks still audible         |
| Reverberant conference room  | Late tails reduced   | No effect — only spectral    |
| Low-bitrate phone call       | Bandwidth-extended-feel | Hiss reduced, codec artifacts remain |

The handler does **not** wrap librosa — the comparison is documentation
only, to set expectations against the most common "noise reduction" recipe
in the wild.

## Deployment

```bash
# Build the image (in this directory)
docker build -t runpod-deepfilternet .

# Push to your registry
docker push <your-registry>/runpod-deepfilternet:latest
```

Then point RunPod Serverless at the image. The first cold-start downloads
DFN3 weights into `TORCH_HOME` (~30 MB) and pays the model-init cost; every
subsequent invocation hits the cached `_DF_STATE` and skips that overhead.

## Performance

| Hardware                     | 30 s of 48 kHz mono | Notes                                 |
|------------------------------|---------------------|---------------------------------------|
| Intel Xeon CPU (8 vCPU)      | ~5 s                | Real-time-grade                       |
| NVIDIA RTX 4090              | ~1 s                | ~5× faster than CPU                   |
| NVIDIA RTX A4000             | ~1.5 s              | Sweet spot for cost                   |

Memory: ~600 MB resident with DFN3 loaded. The container disk requirement
is small (8 GB) since the model is tiny.

## Limitations / non-goals

- DFN is **speech-only**. Don't feed it music — it will mangle stems. Use
  [runpod-demucs](../runpod-demucs/) for music source separation.
- Output is **mono**. If you need stereo, set `output_channels: 2` and we
  duplicate the mono enhanced track — but DFN itself doesn't model
  stereo image.
- VAD is via classic **WebRTC VAD** (energy + spectral envelope on 10/20/30
  ms frames). For diarization-quality VAD use the pyannote VAD model in
  [runpod-diarize](../runpod-diarize/).

## License

- **DeepFilterNet** code & weights: MIT (see upstream repo).
- **pyloudnorm**: MIT.
- **webrtcvad**: BSD-3.
- This handler: same MIT terms as the rest of the `runpod-*` workers in this repo.

## Testing

The included `test_handler.py` mocks `df`, `torch`, `torchaudio`,
`soundfile`, `pyloudnorm`, and `webrtcvad` — so it runs on a plain CPU
machine with only `numpy` available:

```bash
python3 test_handler.py
```

Expected final line: `ALL TESTS PASSED`.

<div align="center">

<img src="https://raw.githubusercontent.com/fodorad/exordium/main/docs/assets/logo.svg" alt="Exordium" width="320"/>

<br/>

**Collection of Preprocessing Functions and Deep Learning Methods for Multimodal Feature Extraction**

[![GitHub Release](https://img.shields.io/github/v/release/fodorad/exordium?color=purple)](https://github.com/fodorad/exordium/releases)
[![PyPI](https://img.shields.io/pypi/v/exordium?color=purple)](https://pypi.org/project/exordium/)
[![CI](https://github.com/fodorad/exordium/workflows/CI/badge.svg)](https://github.com/fodorad/exordium/actions)
[![codecov](https://codecov.io/gh/fodorad/exordium/graph/badge.svg?token=SW94492IHY)](https://codecov.io/gh/fodorad/exordium)
[![Docs](https://img.shields.io/badge/docs-online-blue?logo=githubpages)](https://fodorad.github.io/exordium/)
<br/>
[![Python](https://img.shields.io/badge/python-3.13%2B-3776AB?logo=python&logoColor=white)](https://www.python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11.0+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000)](https://github.com/astral-sh/ruff)
[![License](https://img.shields.io/badge/license-MIT-yellow)](LICENSE)

</div>

---

Exordium is a comprehensive toolkit for **multimodal feature extraction** across audio, video, and text modalities. It provides preprocessing functions, utility tools, and deep learning wrappers for processing and analyzing multimodal data.

## Features

### Audio

| Functionality | Model / Method | Output |
|---|---|---|
| I/O | load, save, resample | waveform |
| Spectral features | MFCC, Mel-spectrogram (with pre-emphasis) | spectrogram |
| Low-level descriptors | [OpenSMILE](https://github.com/audeering/opensmile) — eGeMAPSv02 | 88-d vector |
| Audio–language embeddings | [CLAP](https://github.com/LAION-AI/CLAP) (laion/larger_clap_music_and_speech) | 512-d vector |
| Speech representations | [Wav2Vec2](https://huggingface.co/facebook/wav2vec2-base-960h) (base-960h / [emotion-iemocap](https://huggingface.co/speechbrain/emotion-recognition-wav2vec2-IEMOCAP)) | (T, 768) |
| Speech representations | [WavLM](https://huggingface.co/microsoft/wavlm-base-plus) (microsoft/wavlm-base/base+/large) | (T, 768/1024) per layer |
| Speech emotion features | [emotion2vec+](https://github.com/ddlBoJack/emotion2vec) (emotion2vec_plus_seed) | (T, 768) |

### Video

#### Face Detection & Tracking

| Functionality | Model / Method | Output |
|---|---|---|
| Face detection | [YOLOv8-Face](https://github.com/akanametov/yolo-face) (arnabdhar/YOLOv8-Face-Detection) | bounding boxes |
| Face detection + keypoints | [YOLO11-pose](https://github.com/zjykzj/YOLO11Face) (yolo11n/s-pose_widerface) | bounding boxes + 5-pt keypoints |
| Multi-face tracking | IoU-based tracker | track IDs across frames |
| Face-ID tracking | [AdaFace](https://github.com/mk-minchul/AdaFace) (IResNet-18/50/101, CVPR 2022) + IoU gating | track IDs with identity recovery |
| Protagonist extraction | IoU tracklets + [AdaFace](https://github.com/mk-minchul/AdaFace) global clustering (agglomerative, `FaceClusterTracker`) | single protagonist track |
| Streaming tracking | `StreamingFacePipeline`: detector + online tracker, frame by frame | track IDs, provisional protagonist, stability flag |

#### Face Analysis

| Functionality | Model / Method | Output |
|---|---|---|
| Dense facial landmarks | [MediaPipe FaceMesh](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) (face_landmarker.task) | 478 × (x, y) |
| Iris landmarks | [MediaPipe Iris](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) | 71 eye pts + 5 iris pts, EAR, diameters |
| Head pose | [6DRepNet](https://github.com/thohemp/6DRepNet) (300W-LP + AFLW2000) | yaw, pitch, roll (degrees) |
| Head pose (full rotation) | [6DRepNet360](https://github.com/thohemp/6DRepNet360) (300W-LP + CMU Panoptic) | rotation matrix, yaw, pitch, roll (degrees), facing vector |
| Gaze estimation | [L2CS-Net](https://github.com/Ahmednull/L2CS-Net) (ResNet-50, MPIIFaceGaze) | pitch, yaw (radians) |
| Gaze target estimation | [Gaze-LLE](https://github.com/fkryan/gazelle) (DINOv2 ViT-B/L, GazeFollow / ChildPlay) | 64×64 target heatmap + in/out-of-frame score per person |
| Gaze target estimation | [PaGE](https://github.com/OctopusWen/PaGE) (DINOv3 ViT-S/S+/B, scene + head crop; weights under the [DINOv3 License](https://huggingface.co/Octopus1/page-vitb/blob/main/DINOv3_LICENSE.md)) | 64×64 target heatmap + in/out-of-frame score per person |
| Facial action units | [OpenGraphAU](https://github.com/lingjivoo/OpenGraphAU) (Swin-T backbone) | 41-dim AU intensity vector |

#### Deep Visual Features

| Functionality | Model / Method | Output |
|---|---|---|
| Video features | [Swin Transformer](https://github.com/microsoft/Swin-Transformer) (tiny/small/base) | 768-d / 768-d / 1024-d |
| Face identity embeddings | [AdaFace](https://github.com/mk-minchul/AdaFace) (IResNet-18/50/101, CVPR 2022) | 512-d L2-normalised |
| Face appearance features | [FAb-Net](https://www.robots.ox.ac.uk/~vgg/research/unsup_learn_watch_faces/index.html) | 256-d |
| Vision–language embeddings | [CLIP](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K) (ViT-H/14, laion2B) | 1024-d |
| Self-supervised visual features | [DINOv2](https://huggingface.co/facebook/dinov2-base) (small/base/large/giant) | 384 / 768 / 1024 / 1536-d |
| Facial expression features | [EmotiEffNet](https://github.com/sb-ai-lab/EmotiEffLib) (EfficientNet-B0/B2, AffectNet) | 1280-d / 1408-d |
| Universal face features | [FaRL](https://github.com/FacePerceiver/FaRL) (CLIP ViT-B/16, LAION-Face 20M, CVPR 2022) | 512-d |
| Facial video features | [MARLIN](https://github.com/ControlNet/MARLIN) (ViT, 16-frame clips, CVPR 2023) | 384 / 768 / 1024-d |

### Text

| Functionality | Model / Method | Output |
|---|---|---|
| Speech-to-text | [Whisper](https://github.com/openai/whisper) (OpenAI) | transcript |
| Word-level timestamps | Whisper + [torchaudio MMS_FA](https://pytorch.org/audio/stable/pipelines.html#mms-fa) or [whisperX](https://github.com/m-bain/whisperX) forced alignment | word (start, end, score) |
| Transcript re-alignment | fuzzy search of known transcript in word stream ([rapidfuzz](https://github.com/rapidfuzz/RapidFuzz)) | segment (start, end, score) |
| Annotation validation | `SpeechAlignmentPipeline` facade — transcribe, align, evaluate, re-segment | metrics + accept/recut/drop decisions |
| Transcript metrics | `TranscriptEvaluator` — raw + Whisper-normalized WER/CER, `rapidfuzz` similarity, `xml-roberta` semantic cosine | `TranscriptMetrics` + `is_acceptable` |
| Contextual embeddings | [BERT](https://huggingface.co/bert-base-uncased) (bert-base-uncased) | (T, 768) |
| Contextual embeddings | [RoBERTa](https://huggingface.co/roberta-large) (roberta-large) | (T, 1024) |
| Multilingual embeddings | [XML-RoBERTa](https://huggingface.co/xlm-roberta-base) (xlm-roberta-base) | (T, 768) |

### Utilities

- **Device management** — GPU/CPU selection via `get_torch_device`
- **Caching** — `@load_or_create` decorator (safetensors, npy, pkl, fdet, vdet, track)
- **Normalization** — global, per-feature, sliding-window
- **Padding** — fixed-length sequence padding and masking
- **Loss functions** — Bell, ecl1 losses
- **Concurrency** — thread- and process-pool helpers

---

## Installation

> **Requires [uv](https://docs.astral.sh/uv/).**

```bash
uv pip install exordium          # base only
uv pip install exordium[all]     # all optional dependencies
uv pip install exordium[audio]   # audio extras only
uv pip install exordium[video]   # video extras only
uv pip install exordium[text]    # text extras only (includes whisperX)
```

Install uv if you don't have it yet:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Extras

| Extra | Dependencies |
|---|---|
| `audio` | OpenSMILE, torchaudio — audio feature extraction |
| `text` | transformers, torchaudio, rapidfuzz, whisperX — text, speech & alignment |
| `video` | MediaPipe, Ultralytics, timm — face & video models |
| `all` | all previously described extras |

---

## Development

```bash
git clone https://github.com/fodorad/exordium
cd exordium
uv pip install -e ".[all,dev]"
make check   # lint + type-check + test + docs
```

---

## Documentation

- [API Reference](https://fodorad.github.io/exordium/)
- [Demo Notebooks](https://github.com/fodorad/exordium/tree/main/examples)

---

## Related Projects

### EmotionLinMulT (202X)

Efficient, transformer-based, multi-task emotion detection system.

- Paper: not published yet
- Code: [github.com/fodorad/EmotionLinMulT](https://github.com/fodorad/EmotionLinMulT)

### BlinkLinMulT (2023)

Transformer-based eye blink detection and eye state recognition across 7 public benchmark databases.

- Paper: [BlinkLinMulT: Transformer-based Eye Blink Detection](https://www.mdpi.com/2313-433X/9/10/196)
- Code: [github.com/fodorad/BlinkLinMulT](https://github.com/fodorad/BlinkLinMulT)

### PersonalityLinMulT (2022)

LinMulT trained for Big Five personality trait estimation and sentiment analysis.

- Paper: [Multimodal Sentiment and Personality Perception Under Speech](https://proceedings.mlr.press/v173/fodor22a.html)
- Code: [github.com/fodorad/PersonalityLinMulT](https://github.com/fodorad/PersonalityLinMulT)

### LinMulT

General-purpose multimodal transformer with linear-complexity attention mechanisms.

- Website: [adamfodor.com/LinMulT](https://adamfodor.com/LinMulT/)
- Code: [github.com/fodorad/LinMulT](https://github.com/fodorad/LinMulT)

---

## Contact

**Ádám Fodor** — [adamfodor.com](https://adamfodor.com) · fodorad201@gmail.com

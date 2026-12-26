# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [2.16.0](https://github.com/fodorad/exordium/compare/v2.15.0...v2.16.0) (2026-12-26)


### Features

* **video:** add PaGE gaze-target estimation ([#145](https://github.com/fodorad/exordium/issues/145)) ([5cb71d5](https://github.com/fodorad/exordium/commit/5cb71d513ed411ca9ab2a98b84d830fdf4583063))

## [2.15.0](https://github.com/fodorad/exordium/compare/v2.14.0...v2.15.0) (2026-12-01)


### Features

* **headpose:** add 6DRepNet360 full-rotation head pose wrapper ([#128](https://github.com/fodorad/exordium/issues/128)) ([501ca3c](https://github.com/fodorad/exordium/commit/501ca3ca03e6b68b7d517160c1aa0000336f3b2b))


### Bug Fixes

* **types:** adopt ty 0.0.103 rule names and pin ty exactly ([#122](https://github.com/fodorad/exordium/issues/122)) ([9074a14](https://github.com/fodorad/exordium/commit/9074a14f64ed27617ee94f781c7832b850430967))


### Documentation

* **headpose:** list 6DRepNet360 in README and test the euler convention ([#130](https://github.com/fodorad/exordium/issues/130)) ([a5499d0](https://github.com/fodorad/exordium/commit/a5499d08e267d7fcaf5ab38dfcdc8bc6e850c574))

## [2.14.0](https://github.com/fodorad/exordium/compare/v2.13.0...v2.14.0) (2026-10-27)


### Features

* **gaze:** load your own face tracks with boxes_from_table and --boxes ([#113](https://github.com/fodorad/exordium/issues/113)) ([6f85e88](https://github.com/fodorad/exordium/commit/6f85e889fad9200b036f91fad3d8929944a92523))

## [2.13.0](https://github.com/fodorad/exordium/compare/v2.12.0...v2.13.0) (2026-10-27)


### Features

* **tracking:** add StreamingFacePipeline for live frames ([#112](https://github.com/fodorad/exordium/issues/112)) ([ae5ccef](https://github.com/fodorad/exordium/commit/ae5ccef58faeb714ef39835828ab7b5b2bb366a0))
* **tracking:** add StreamingTracker with provisional protagonist ([#110](https://github.com/fodorad/exordium/issues/110)) ([ea2d33a](https://github.com/fodorad/exordium/commit/ea2d33af54a2e097d3ad8d8a517ae1200b30637f))

## [2.12.0](https://github.com/fodorad/exordium/compare/v2.11.4...v2.12.0) (2026-10-26)


### Features

* **gaze:** add cached video_to_gaze helper ([#103](https://github.com/fodorad/exordium/issues/103)) ([afcd1a1](https://github.com/fodorad/exordium/commit/afcd1a15564822e6f60fa9e9f9bb498e742af3e1))
* **gaze:** add gaze target geometry utilities ([#99](https://github.com/fodorad/exordium/issues/99)) ([9c27ba0](https://github.com/fodorad/exordium/commit/9c27ba0cd210dba1e1a65072e873c1f7252733e0))
* **gaze:** add gaze_table and xlsx/csv export ([#107](https://github.com/fodorad/exordium/issues/107)) ([e62afc7](https://github.com/fodorad/exordium/commit/e62afc7302851be17d5603e4d753c15280e6e0ff))
* **gaze:** add Gaze-LLE gaze target wrapper ([#102](https://github.com/fodorad/exordium/issues/102)) ([583ef23](https://github.com/fodorad/exordium/commit/583ef23f1d5a64e31a3930242b7ed443f1d5e73e))
* **gaze:** native-fps default and heatmap overlay in the example ([#108](https://github.com/fodorad/exordium/issues/108)) ([632e397](https://github.com/fodorad/exordium/commit/632e397404f98323afc1f693d2e9d4d863fa9629))


### Bug Fixes

* **gaze:** key resumable chunks on their inputs ([#106](https://github.com/fodorad/exordium/issues/106)) ([28adf41](https://github.com/fodorad/exordium/commit/28adf41ea1156c0c2683ac8ffcc32a88bbcbb6ee))
* **types:** pass ty 0.0.92 type check ([#100](https://github.com/fodorad/exordium/issues/100)) ([3df73de](https://github.com/fodorad/exordium/commit/3df73defe71b926c2840d8540c07db637c0b36ca))


### Documentation

* **gaze:** add Gaze-LLE benchmark, README row and multispeaker example ([#104](https://github.com/fodorad/exordium/issues/104)) ([22787f7](https://github.com/fodorad/exordium/commit/22787f734f015da321bd319c6b8ad95d24a3ad0a))

## [2.11.4](https://github.com/fodorad/exordium/compare/v2.11.3...v2.11.4) (2026-09-08)


### Bug Fixes

* **gaze:** remove UniGaze support ([#91](https://github.com/fodorad/exordium/issues/91)) ([112bd48](https://github.com/fodorad/exordium/commit/112bd489941b06123f3205c00fe5b72e3775d4c2))

## [2.11.3](https://github.com/fodorad/exordium/compare/v2.11.2...v2.11.3) (2026-08-09)


### Bug Fixes

* widen torch stack to &gt;=2.11 for downstream demos ([73bc9ee](https://github.com/fodorad/exordium/commit/73bc9ee3ea67bdb7774a82079dab0d611a3f211c))

## [2.11.2](https://github.com/fodorad/exordium/compare/v2.11.1...v2.11.2) (2026-08-09)


### Bug Fixes

* lower supported Python floor to 3.12 ([#83](https://github.com/fodorad/exordium/issues/83)) ([ed31e17](https://github.com/fodorad/exordium/commit/ed31e179fe2f0e53d992c8f28b15af605d7218d2))

## [2.11.1](https://github.com/fodorad/exordium/compare/v2.11.0...v2.11.1) (2026-07-26)


### Bug Fixes

* remove blinklinmult dependency to break import cycle ([#77](https://github.com/fodorad/exordium/issues/77)) ([89e7ea4](https://github.com/fodorad/exordium/commit/89e7ea47c7ea9acd4c442f29711d208b0f40ee39))

## [2.11.0](https://github.com/fodorad/exordium/compare/v2.10.1...v2.11.0) (2026-07-21)


### Features

* **text:** add mmBERT/EuroBERT wrappers and token-level pooling mode ([#75](https://github.com/fodorad/exordium/issues/75)) ([3395a95](https://github.com/fodorad/exordium/commit/3395a953657ce9e02f76f1c06e73bcd0277f846a))

## [2.10.1](https://github.com/fodorad/exordium/compare/v2.10.0...v2.10.1) (2026-07-21)


### Bug Fixes

* use release tag for pypa publish Docker action ([#73](https://github.com/fodorad/exordium/issues/73)) ([e70517c](https://github.com/fodorad/exordium/commit/e70517c4412ea80e4c8a98c790c7d94546ccf257))

## [2.10.0](https://github.com/fodorad/exordium/compare/v2.9.1...v2.10.0) (2026-07-21)


### ⚠ BREAKING CHANGES

* exordium.text.xml_roberta and XmlRobertaWrapper are removed with no alias; import XlmRobertaWrapper from exordium.text.xlm_roberta. The semantic model id 'xml-roberta' is no longer accepted; use 'xlm-roberta'.

### Features

* rename xml_roberta to xlm_roberta and add pooled/sequence output contract ([#70](https://github.com/fodorad/exordium/issues/70)) ([74af1ba](https://github.com/fodorad/exordium/commit/74af1ba5b4044e543593fc25a3e8bf4883b32dee))


### Miscellaneous Chores

* release 2.10.0 ([#72](https://github.com/fodorad/exordium/issues/72)) ([7c20008](https://github.com/fodorad/exordium/commit/7c20008790837f25fc6060e82b5bc035ed50eabc))

## [2.9.1](https://github.com/fodorad/exordium/compare/v2.9.0...v2.9.1) (2026-07-17)


### Performance Improvements

* **video:** reuse decoders and batch track decoding ([#62](https://github.com/fodorad/exordium/issues/62)) ([b1d08c2](https://github.com/fodorad/exordium/commit/b1d08c2f8708c1aa896d381b6a86da280c98f92c))

## [2.9.0](https://github.com/fodorad/exordium/compare/v2.8.0...v2.9.0) (2026-07-14)


### Features

* **video:** densify sparse track features onto a gap-free frame grid ([2a4368c](https://github.com/fodorad/exordium/commit/2a4368cecc38bcf405273076078963496ebab4f3))
* **video:** densify sparse track features onto a gap-free frame grid ([cfde4a6](https://github.com/fodorad/exordium/commit/cfde4a6b4c59fcc8765718040b16cac5eed7109e))
* **video:** densify sparse track features onto a gap-free frame grid ([e873536](https://github.com/fodorad/exordium/commit/e8735364a9752cc6618a35fc2669a4b851035288))

## [2.8.0](https://github.com/fodorad/exordium/compare/v2.7.0...v2.8.0) (2026-07-14)


### Features

* FaRL face wrapper, mirrored weights, and the torch 2.13 stack ([0a4aea7](https://github.com/fodorad/exordium/commit/0a4aea71bf6ca036cba5fb236dce29740eddcb1e))
* **video:** add FaRL face wrapper; serve EmotiEffNet and FaRL weights from the mirror ([f623f86](https://github.com/fodorad/exordium/commit/f623f860038242737c796de2f29e262d15418e9f))


### Bug Fixes

* **deps:** upgrade the torch stack to torch 2.13 as a matched set ([#48](https://github.com/fodorad/exordium/issues/48)) ([aa38394](https://github.com/fodorad/exordium/commit/aa383945835bd941f310211b69a240cc64b7dc5a))

## [2.7.0](https://github.com/fodorad/exordium/compare/v2.6.2...v2.7.0) (2026-07-13)


### Features

* **models:** load wrappers without downloading weights; cut CI from 30min to 2min ([#46](https://github.com/fodorad/exordium/issues/46)) ([9301d93](https://github.com/fodorad/exordium/commit/9301d93ac159527a644d1223ad97240e7600fa65))

## [2.6.2](https://github.com/fodorad/exordium/compare/v2.6.1...v2.6.2) (2026-07-11)


### Bug Fixes

* marlin crop-size crash ([#39](https://github.com/fodorad/exordium/issues/39)) ([934c3a6](https://github.com/fodorad/exordium/commit/934c3a6141e9ce8bb6e0d6f1cbcf2f75d5469963))

## [2.6.1](https://github.com/fodorad/exordium/compare/v2.6.0...v2.6.1) (2026-07-10)


### Bug Fixes

* decode Whisper long-form so audio beyond the 30s window is transcribed ([#36](https://github.com/fodorad/exordium/issues/36)) ([e863e6d](https://github.com/fodorad/exordium/commit/e863e6d2dfe9cde049ea20791dbcd8c0845f08be))

## [2.6.0](https://github.com/fodorad/exordium/compare/v2.5.0...v2.6.0) (2026-07-09)


### Features

* whisper upgrade — word timestamps, alignment, metrics ([#34](https://github.com/fodorad/exordium/issues/34)) ([536eca4](https://github.com/fodorad/exordium/commit/536eca422c5725556a61715695cc28640ed486f0))

## [2.5.0](https://github.com/fodorad/exordium/compare/v2.4.1...v2.5.0) (2026-07-07)


### Features

* add FaceClusterTracker for protagonist face-track extraction ([#30](https://github.com/fodorad/exordium/issues/30)) ([e174fc0](https://github.com/fodorad/exordium/commit/e174fc0b1c75476c4729a7814ca6177cc22df219))

## [2.4.1](https://github.com/fodorad/exordium/compare/v2.4.0...v2.4.1) (2026-06-28)


### Bug Fixes

* run CI on push to main so the badge stays current ([#28](https://github.com/fodorad/exordium/issues/28)) ([4e293f9](https://github.com/fodorad/exordium/commit/4e293f924afaffc091b3a5bad352c4a0d02842db))

## [2.4.0](https://github.com/fodorad/exordium/compare/v2.3.1...v2.4.0) (2026-04-13)


### Features

* AdaFace identity-aware tracker with IoU-gated embedding matching ([#14](https://github.com/fodorad/exordium/issues/14)) ([9a4dc14](https://github.com/fodorad/exordium/commit/9a4dc1420655e8ee7339a334c7c102843e7ba252))

## [2.3.1](https://github.com/fodorad/exordium/compare/v2.3.0...v2.3.1) (2026-04-11)


### Bug Fixes

* bump PyTorch ecosystem to 2.11 ([#10](https://github.com/fodorad/exordium/issues/10)) ([a4a8bc3](https://github.com/fodorad/exordium/commit/a4a8bc306e1e7c5642b457c52b16f6ab1975c428))

## [2.3.0](https://github.com/fodorad/exordium/compare/v2.2.0...v2.3.0) (2026-04-11)


### Features

* support pretrained MARLIN facial video feature extraction ([#8](https://github.com/fodorad/exordium/issues/8)) ([5b81613](https://github.com/fodorad/exordium/commit/5b81613daeff225821c0094651986a76935eeeb5))

## [2.2.0](https://github.com/fodorad/exordium/compare/v2.1.0...v2.2.0) (2026-03-30)


### Features

* support pretrained EmotiEffNet ([3180453](https://github.com/fodorad/exordium/commit/3180453752428f3e43bf69c45502fe6e980dbbb5))
* support pretrained emotion2vec+ seed ([6df3848](https://github.com/fodorad/exordium/commit/6df38481bce32813ccbf087b220dda0f8a6f395d))
* support pretrained wav2vec2 on emotion classification (iemocap, 4-class) ([e625e8b](https://github.com/fodorad/exordium/commit/e625e8b31b41b0576992f0781d0cd21851fba371))

## [2.1.0](https://github.com/fodorad/exordium/compare/v2.0.0...v2.1.0) (2026-03-26)


### Features

* add DINOv2 as deep feature extractor, update demo and docs ([c7ccc27](https://github.com/fodorad/exordium/commit/c7ccc27550da2af4b238675d996fdabb1aafff83))

## [2.1.0] — 2026-03-26

### Added
- DINOv2 wrapper (`DINOv2Wrapper`) — HuggingFace Transformers-based ViT encoder with four variants: small (384-d), base (768-d), large (1024-d), giant (1536-d); L2-normalised CLS-token embeddings

---

## [2.0.0] — 2026-03-23

### Added
- YOLO11-pose face detector (`YoloFace11Detector`) — bounding boxes + 5-point facial keypoints from [zjykzj/YOLO11Face](https://github.com/zjykzj/YOLO11Face), weights auto-downloaded
- YOLOv8 face detector (`YoloFaceV8Detector`) — bounding-box-only detection via [arnabdhar/YOLOv8-Face-Detection](https://huggingface.co/arnabdhar/YOLOv8-Face-Detection)
- `FaceDetector` abstract base class unifying all detector subclasses with shared `detect_image`, `detect_frame_dir`, `detect_video` pipeline
- `crop_eye_regions` supporting both YOLO11 5-pt coarse keypoints and FaceMesh 478-pt dense landmarks
- 6DRepNet head pose wrapper (`SixDRepNetWrapper`) — yaw, pitch, roll in degrees (300W-LP + AFLW2000)
- UniGaze wrapper (`UnigazeWrapper`) — ViT-based gaze estimation with roll correction support
- `GazeWrapper` abstract base class for interchangeable gaze models
- `build_facemesh_region_colors` and `FACEMESH_REGION_COLORS` for regional landmark visualization
- `FaceMesh478Regions` landmark index groups (eyes, eyebrows, nose, mouth, face oval)
- Swin Transformer wrapper (`SwinTWrapper`) — tiny/small/base variants, 768-d / 1024-d features
- CLIP wrapper (`ClipWrapper`) — ViT-H/14 laion2B, 1024-d L2-normalised embeddings
- `load_or_create` decorator extended with safetensors (`st`) format alongside npy, pkl, fdet, vdet, track
- `batch_iterator` and `to_uint8_tensor` utilities in `video.core.io`
- `Video` context manager and `iter_batches` for memory-efficient video frame streaming
- GitHub Actions CI/CD pipelines (ci.yml, cd.yml, docs.yml) with hatch-vcs auto-versioning
- Sphinx + sphinx-autoapi + Furo documentation deployed to GitHub Pages
- PEP 257 attribute docstrings across all modules — Sphinx autoapi renders full descriptions for every module-level constant, class attribute, and dataclass field
- SVG logo (`docs/assets/logo.svg`) and absolute raw GitHub URL in README for correct PyPI rendering
- Codecov integration in CI pipeline with explicit `coverage.xml` upload and single-matrix upload guard
- Example notebooks for every module with consistent `| Stage | Model | Output |` pipeline tables
- Python 3.13 support; `py.typed` PEP 561 marker

### Changed
- `FaceMeshWrapper` upgraded to MediaPipe Tasks API (`FaceLandmarker`) — replaces deprecated `mp.solutions.face_mesh`; model auto-downloaded to `~/.cache/mediapipe_models/`
- Face detection API unified: all detectors return `FrameDetections` / `VideoDetections` with `Detection` dataclass objects
- `Detection` dataclass made frozen and `kw_only`; subclasses `DetectionFromImage`, `DetectionFromVideo`, `DetectionFromNp`, `DetectionFromTorchTensor` route based on source type via `DetectionFactory`
- `visualize_landmarks` made type-preserving: tensor input returns tensor, numpy returns numpy
- Bounding box format standardised to `bb_xywh` (long tensor) throughout; `bb_xyxy` is a computed property
- `Track` and `VideoDetections` serialisation uses safetensors by default
- `VisualModelWrapper` and `AudioModelWrapper` base classes aligned: `__call__` returns tensors, `track_to_feature` / `audio_to_feature` returns numpy via `@load_or_create`
- Package build system migrated from setuptools to Hatch + hatch-vcs (PEP 517/518)
- Sphinx docs front page rewritten: feature bullet lists, example notebooks table, Related Projects

### Fixed
- All 157 ruff errors (D100, E501, F401, E741, D417, TC006) resolved across the codebase
- `ty` type-check errors in `iris.py`, `facemesh.py`, `detection.py`, `base.py`
- Sphinx docs build: 0 warnings

### Removed
- `RetinaFaceDetector` (replaced by YOLO11 / YOLOv8 detectors)
- MediaPipe face detector (replaced by YOLO11 / BlazeFace)
- `TDDFA_V2` head pose module (replaced by `SixDRepNetWrapper`)
- Blur detection and IoU tracker standalone modules (functionality absorbed into core)
- `OpenFaceWrapper` action unit module (replaced by `OpenGraphAuWrapper`)
- ResNet visual feature wrapper (replaced by CLIP, SwinT, FAb-Net)
- Submodule dependencies

---

## [1.4.0] — 2024-03-01

### Added
- WavLM wrapper (`WavlmWrapper`) — base / base+ / large variants, layer-wise hidden states (768-d / 1024-d)
- `batch_audio_to_features` for variable-length batched inference in Wav2Vec2 and WavLM

---

## [1.3.0] — 2023-10-01

### Added
- OpenGraphAU wrapper (`OpenGraphAuWrapper`) — 41-dim AU intensity vector using Swin-T backbone
- `AU_REGISTRY` with 41 bilateral action unit definitions

---

## [1.2.0] — 2023-06-01

### Added
- 3DDFA_V2 head pose estimation integrated as core feature (pitch, yaw, roll in degrees)
- CLAP wrapper (`ClapWrapper`) — laion/larger_clap_music_and_speech, 512-d audio–language embeddings
- BlinkDenseNet121 wrapper — per-eye open/closed probability with `predict_frame` and `predict_pipeline`
- L2CS-Net gaze wrapper (`L2csNetWrapper`) — ResNet-50, MPIIFaceGaze, pitch/yaw in radians
- Blur detection module

---

## [1.1.0] — 2023-01-01

### Added
- Wav2Vec2 wrapper (`Wav2vec2Wrapper`) — facebook/wav2vec2-base-960h, (T, 768) representations
- RoBERTa wrapper — roberta-large, token-level and sentence-level embeddings (1024-d)
- IoU-based multi-face tracker for temporal track assignment and merging
- R2Plus1D video feature extractor

---

## [1.0.0] — 2022-09-01

### Added
- Initial public release
- Audio: I/O, MFCC / Mel-spectrogram, prosody (pitch, energy, voice ratio), OpenSMILE eGeMAPSv02
- Video: FaceMesh 478-pt dense landmarks, MediaPipe Iris, FAb-Net (256-d face features), CLIP
- Text: BERT (bert-base-uncased, 768-d), Whisper speech-to-text, XML-RoBERTa (xlm-roberta-base, 768-d)
- Utilities: device management, `@load_or_create` caching, normalization, padding, loss functions (MSE, CCC)
- PyPI package with optional extras: audio, video, text, all

---

[2.0.0]: https://github.com/fodorad/exordium/compare/v1.4.0...v2.0.0
[1.4.0]: https://github.com/fodorad/exordium/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/fodorad/exordium/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/fodorad/exordium/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/fodorad/exordium/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/fodorad/exordium/releases/tag/v1.0.0

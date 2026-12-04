# DeepGuard: Multimodal Audio-Video Deepfake Detection

A multimodal deepfake detection web application combining visual face-manipulation detection, audio spoofing/TTS detection, and lip-speech synchronization analysis.

## Architecture
- **Visual Branch (`best_video_detector.pth`, threshold `0.54`):** MTCNN face alignment (`224x224`) -> fine-tuned ResNet-18 embeddings (`resnet18_finetuned.pth`) -> BiMamba temporal classifier trained across FaceForensics++ and Celeb-DF v2.
- **Audio Branch (`best_audio_detector.pth`, threshold `0.30`):** 80 Hz high-pass filtering + RMS VAD silence trimming -> Log-Mel spectrograms -> 2D-CNN + BiMamba + BiGRU detector trained jointly on NaturalSpeech-v2 and ASVspoof 2019 LA.
- **Multimodal & Lip-Sync Analysis:** Cross-modal Mamba fusion (`best_multimodal_mamba.pth`) and audio-visual lip-sync verification served via a local web UI (`app.py`).

## Audio Cross-Domain Benchmarks (`thr = 0.30`)
| Split | Clips | ROC-AUC | EER | Real FAR |
| :--- | ---: | ---: | ---: | ---: |
| NaturalSpeech-v2 Val | 372 | `1.0000` | `0.00%` | `0.54%` |
| NaturalSpeech-v2 Unseen Test | 344 | `0.9899` | `5.23%` | `1.16%` |
| ASVspoof 2019 LA Dev (Speaker-Disjoint) | 24,844 | `0.9719` | `9.07%` | `19.82%` |
| ASVspoof 2019 LA Eval (Unseen Attacks A07–A19) | 71,237 | `0.8656` | `21.08%` | `18.49%` |

## Zero-Shot FakeAVCeleb Evaluation (24 Unseen Clips, 4 Categories)
- **RealVideo-RealAudio pass rate:** `6/6` (`100.0%`)
- **Audio accuracy (`thr = 0.30`):** `21/24` (`87.5%`)
- **Overall accuracy:** `19/24` (`79.2%`)

## Quickstart
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```
Open `http://localhost:8080` in your browser. Supports Apple Silicon (`mps`), CUDA, and CPU automatically, with FFmpeg bundled via `imageio-ffmpeg`.

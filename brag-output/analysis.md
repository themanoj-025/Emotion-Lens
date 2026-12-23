# EmotionLens — Repository Analysis (`brag-output/analysis.md`)

## One-Sentence Summary
Live webcam tracking with confidence overlays, temporal stability graphs, and Grad-CAM activation maps.

## Tech Stack
- Python
- Docker
- Docker Compose

## Key Capabilities (From README.md)
- **Haar Cascade Face Detection:** Localizes human faces in raw video frames
- **CNN Emotion Classification:** Scales bounding crops to 48×48 grayscale
- **Temporal Smoothing:** Employs rolling window buffer smoothing to stabilize

## Top-Level Layout
- assets/
- docs/
- logs/
- pages/
- tests/
- utils/
- api_models.py
- api_routes.py

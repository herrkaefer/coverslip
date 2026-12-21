# EEG / Biosignal 2D Classification Application (Planned)

Future vertical app demonstrating how multi-channel physiological signals (EEG / ECG),
represented as 2D `(channels x time)` matrices or STFT time-frequency spectrograms, plug
into the exact same Coverslip `ModelRegistry`, async FastAPI backend, and SQL monitoring.

## Planned Scope
- **Input**: Multi-channel EEG/ECG window converted to a 2D tensor or spectrogram image.
- **Model**: Lightweight PyTorch 2D CNN (e.g. EEGNet / ResNet-2D on time-frequency maps).
- **Output**: Class probabilities, confidence/entropy score, and saliency heatmap overlay.

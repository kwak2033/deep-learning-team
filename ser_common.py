"""
ser_common.py
=============
학습(train_cnn.py)과 실시간 추론(realtime_emotion_cnn.py)이 공유하는 모듈.
전처리 파라미터/모델/라벨을 한 곳에 모아 학습=추론 전처리 일치를 보장한다.

[7클래스 버전]
RAVDESS의 calm(02)을 neutral(01)에 병합 → 7감정.
이렇게 하면 (1) calm/neutral 혼동이 사라져 정확도가 오르고,
(2) 나중에 쓸 AI Hub 한국어 데이터(7감정: happiness/angry/disgust/fear/
    neutral/sadness/surprise)와 라벨 구조가 미리 맞는다.

⚠️ 학습 후에는 CONFIG 값을 바꾸지 말 것 (체크포인트와 불일치).
"""

import numpy as np
import librosa
import torch
import torch.nn as nn

# ------------------------------------------------------------------
# 1) 전처리 파라미터 (학습=추론 동일하게 사용되는 단일 진실 공급원)
# ------------------------------------------------------------------
CONFIG = {
    "sr": 22050,
    "duration": 3.0,
    "n_fft": 1024,
    "hop_length": 512,
    "n_mels": 128,
}

# RAVDESS 감정 코드(파일명 3번째 필드) → 라벨명  (02 calm을 neutral로 병합)
EMOTION_CODE_TO_NAME = {
    "01": "neutral", "02": "neutral",   # calm → neutral
    "03": "happy",   "04": "sad",
    "05": "angry",   "06": "fearful",
    "07": "disgust", "08": "surprised",
}
# 고정된 클래스 순서 (7개)
LABELS = ["neutral", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
LABEL_TO_IDX = {name: i for i, name in enumerate(LABELS)}


# ------------------------------------------------------------------
# 2) 파형 → 멜 스펙트로그램 (학습/추론 공통)
# ------------------------------------------------------------------
def waveform_to_mel(y: np.ndarray, sr: int) -> np.ndarray:
    """임의 길이 파형 → 고정 크기 멜 스펙트로그램(정규화).
    출력 shape: (n_mels, frames), 값 범위 약 [0, 1]"""
    y = np.asarray(y, dtype=np.float32)

    if sr != CONFIG["sr"]:
        y = librosa.resample(y, orig_sr=sr, target_sr=CONFIG["sr"])
    sr = CONFIG["sr"]

    target_len = int(CONFIG["duration"] * sr)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    else:
        y = y[:target_len]

    mel = librosa.feature.melspectrogram(
        y=y, sr=sr,
        n_fft=CONFIG["n_fft"], hop_length=CONFIG["hop_length"],
        n_mels=CONFIG["n_mels"],
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)   # 약 [-80, 0]
    mel_norm = (mel_db + 80.0) / 80.0               # 약 [0, 1]
    return mel_norm.astype(np.float32)


# ------------------------------------------------------------------
# 3) CNN 모델
# ------------------------------------------------------------------
class EmotionCNN(nn.Module):
    """멜 스펙트로그램(1채널) → 감정 분류 CNN."""

    def __init__(self, n_classes: int = len(LABELS)):
        super().__init__()

        def conv_block(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(
            conv_block(1, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            conv_block(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):                 # x: (B, 1, n_mels, frames)
        x = self.features(x)
        x = self.pool(x).flatten(1)       # (B, 256)
        return self.classifier(x)         # (B, n_classes)


def mel_to_tensor(mel: np.ndarray) -> torch.Tensor:
    """(n_mels, frames) → (1, n_mels, frames) float tensor."""
    return torch.from_numpy(mel).unsqueeze(0)

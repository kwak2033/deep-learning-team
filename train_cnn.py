"""
train_cnn.py
============
RAVDESS 음성으로 멜 스펙트로그램 → CNN 감정인식 모델 학습 (7클래스).

▶ VSCode에서 실행하는 법:
   1) 아래 [설정] 의 DATA_DIR 을 본인 RAVDESS 경로로 수정
   2) 오른쪽 위 ▶ (Run Python File) 버튼 클릭
   * 커맨드라인 인자 필요 없음.

준비: RAVDESS 음성(215MB) 다운로드 후 압축 해제
   https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1

특징:
   - calm을 neutral에 병합한 7클래스
   - 배우(speaker) 기준 train/val 분리 → 화자 누수 없는 정직한 검증
   - 파형 증강(게인/노이즈/시간이동) + SpecAugment 로 과적합 완화
   - val 최고 시점 체크포인트 저장 (스크립트와 같은 폴더에 ser_cnn_best.pt)
"""

import glob
import os
import random

import numpy as np
import librosa
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from ser_common import (
    CONFIG, LABELS, LABEL_TO_IDX, EMOTION_CODE_TO_NAME,
    waveform_to_mel, mel_to_tensor, EmotionCNN,
)

# ==================================================================
# [설정]  ← 이 부분만 본인 환경에 맞게 수정하세요
# ==================================================================
DATA_DIR = r'C:/Users/User/Downloads/Audio_Speech_Actors_01-24'  # RAVDESS 경로
EPOCHS = 60
BATCH_SIZE = 32
LR = 3e-4
USE_PITCH_SHIFT = False   # True면 일반화 더 좋아지지만 학습이 느려짐
# ==================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.join(BASE_DIR, "ser_cnn_best.pt")   # 스크립트 옆에 저장

# 검증용으로 빼둘 배우 (홀수=남성, 짝수=여성 → 성별 균형 2:2)
VAL_ACTORS = {21, 22, 23, 24}


def parse_filename(path: str):
    """RAVDESS 파일명 → (emotion_idx, actor_id). 예: 03-01-06-01-02-01-12.wav"""
    name = os.path.splitext(os.path.basename(path))[0]
    parts = name.split("-")
    label_name = EMOTION_CODE_TO_NAME[parts[2]]
    actor_id = int(parts[6])
    return LABEL_TO_IDX[label_name], actor_id


class RavdessMelDataset(Dataset):
    """train: 원파형 보관 후 매번 증강+멜 / val: 멜 미리 계산."""

    def __init__(self, files, train=False):
        self.train = train
        self.items = []  # (waveform 또는 mel, label)
        desc = "로딩(train)" if train else "로딩(val)"
        for path in tqdm(files, desc=desc):
            label, _ = parse_filename(path)
            y, _ = librosa.load(path, sr=CONFIG["sr"])
            if train:
                self.items.append((y.astype(np.float32), label))   # 증강용 원파형
            else:
                self.items.append((waveform_to_mel(y, CONFIG["sr"]), label))

    def __len__(self):
        return len(self.items)

    def _augment_waveform(self, y):
        sr = CONFIG["sr"]
        y = y * np.random.uniform(0.8, 1.2)                          # 게인
        if np.random.rand() < 0.5:                                   # 노이즈
            y = y + np.random.randn(len(y)).astype(np.float32) * np.random.uniform(0.001, 0.008)
        if np.random.rand() < 0.5:                                   # 시간 이동
            shift = np.random.randint(-int(0.2 * sr), int(0.2 * sr))
            y = np.roll(y, shift)
        if USE_PITCH_SHIFT and np.random.rand() < 0.3:               # 피치(옵션, 느림)
            y = librosa.effects.pitch_shift(y, sr=sr, n_steps=np.random.uniform(-2, 2))
        return y.astype(np.float32)

    def _spec_augment(self, mel):
        mel = mel.copy()
        n_mels, n_frames = mel.shape
        f = random.randint(0, 15)
        if f > 0:
            f0 = random.randint(0, max(0, n_mels - f))
            mel[f0:f0 + f, :] = 0.0
        t = random.randint(0, 20)
        if t > 0:
            t0 = random.randint(0, max(0, n_frames - t))
            mel[:, t0:t0 + t] = 0.0
        return mel

    def __getitem__(self, idx):
        data, label = self.items[idx]
        if self.train:
            mel = waveform_to_mel(self._augment_waveform(data), CONFIG["sr"])
            mel = self._spec_augment(mel)
        else:
            mel = data
        return mel_to_tensor(mel), label


def run_epoch(model, loader, criterion, optimizer, device, train):
    model.train() if train else model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    bar = tqdm(loader, desc=("train" if train else " val "), leave=False)
    with torch.set_grad_enabled(train):
        for x, y in bar:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += x.size(0)
            bar.set_postfix(loss=f"{loss_sum/total:.3f}", acc=f"{correct/total:.3f}")
    return loss_sum / total, correct / total


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[디바이스] {device}")
    print(f"[클래스] {LABELS}")

    if not os.path.isdir(DATA_DIR):
        raise SystemExit(f"DATA_DIR 경로가 없습니다: {DATA_DIR}\n"
                         f"→ train_cnn.py 상단 [설정]의 DATA_DIR 을 수정하세요.")

    files = glob.glob(os.path.join(DATA_DIR, "**", "*.wav"), recursive=True)
    if not files:
        raise SystemExit(f"wav 파일을 찾지 못했습니다: {DATA_DIR}")

    train_files, val_files = [], []
    for f in files:
        _, actor = parse_filename(f)
        (val_files if actor in VAL_ACTORS else train_files).append(f)
    print(f"[데이터] 총 {len(files)} | train {len(train_files)} / val {len(val_files)} "
          f"(검증 배우 {sorted(VAL_ACTORS)})")

    train_ds = RavdessMelDataset(train_files, train=True)
    val_ds = RavdessMelDataset(val_files, train=False)
    # Windows 안정성: num_workers=0
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = EmotionCNN().to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_acc = 0.0
    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer, device, True)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, optimizer, device, False)
        scheduler.step()
        flag = ""
        if va_acc > best_acc:
            best_acc = va_acc
            torch.save({"state_dict": model.state_dict(), "labels": LABELS,
                        "config": CONFIG, "val_acc": va_acc}, OUT_PATH)
            flag = "  ← best 저장"
        print(f"[{epoch:3d}/{EPOCHS}] train loss {tr_loss:.3f} acc {tr_acc:.3f} | "
              f"val loss {va_loss:.3f} acc {va_acc:.3f}{flag}")

    print(f"\n완료. 최고 검증 정확도: {best_acc:.3f}  → {OUT_PATH}")


if __name__ == "__main__":
    main()

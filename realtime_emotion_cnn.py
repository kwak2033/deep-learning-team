"""
realtime_emotion_cnn.py
=======================
train_cnn.py 로 학습한 멜+CNN 모델로 실시간 마이크 감정인식.
전처리는 ser_common.py 를 그대로 import → 학습과 100% 동일.

▶ VSCode에서 실행하는 법:
   1) train_cnn.py 로 학습을 먼저 끝내 ser_cnn_best.pt 가 같은 폴더에 있어야 함
   2) (선택) 아래 [설정] 값 수정
   3) 오른쪽 위 ▶ (Run Python File) 버튼 클릭
   * 마이크 권한 허용 필요. Ctrl+C 또는 정지 버튼으로 종료.
"""

import os
import queue
import sys

import numpy as np
import sounddevice as sd
import torch

from ser_common import CONFIG, waveform_to_mel, mel_to_tensor, EmotionCNN

# ==================================================================
# [설정]  ← 필요하면 수정
# ==================================================================
SHOW_SPECTROGRAM = True   # 멜 스펙트로그램 실시간 창 표시
HOP_SEC = 1.0             # 분석 갱신 주기(초)
SILENCE_RMS = 0.005       # 무음 임계값(이보다 조용하면 추론 생략)
# ==================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CKPT_PATH = os.path.join(BASE_DIR, "ser_cnn_best.pt")   # 스크립트 옆 체크포인트
WINDOW_SEC = CONFIG["duration"]                         # 학습과 동일한 분석 길이

audio_q: "queue.Queue[np.ndarray]" = queue.Queue()


def audio_callback(indata, frames, time_info, status):
    if status:
        print(status, file=sys.stderr)
    audio_q.put(indata[:, 0].copy())


def conf_bar(p, width=20):
    f = int(round(p * width))
    return "█" * f + "·" * (width - f)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if not os.path.exists(CKPT_PATH):
        raise SystemExit(f"체크포인트가 없습니다: {CKPT_PATH}\n"
                         f"→ 먼저 train_cnn.py 를 실행해 학습을 끝내세요.")

    ckpt = torch.load(CKPT_PATH, map_location=device)
    labels = ckpt["labels"]
    if ckpt.get("config") != CONFIG:
        print("⚠️  체크포인트 전처리 설정이 ser_common.CONFIG 와 다릅니다 "
              "(성능 저하 가능).", file=sys.stderr)

    model = EmotionCNN(n_classes=len(labels)).to(device).eval()
    model.load_state_dict(ckpt["state_dict"])
    print(f"[로딩] {os.path.basename(CKPT_PATH)} (val_acc={ckpt.get('val_acc', '?')})")
    print(f"[클래스] {labels}\n")

    sr = CONFIG["sr"]
    window_len = int(WINDOW_SEC * sr)
    hop_len = int(HOP_SEC * sr)
    buffer = np.zeros(0, dtype=np.float32)

    spec_artist = None
    if SHOW_SPECTROGRAM:
        import matplotlib.pyplot as plt
        plt.ion()
        fig, ax = plt.subplots(figsize=(8, 3))
        frames = window_len // CONFIG["hop_length"] + 1
        spec_artist = ax.imshow(np.zeros((CONFIG["n_mels"], frames)),
                                aspect="auto", origin="lower", cmap="magma", vmin=0, vmax=1)
        ax.set_title("Mel Spectrogram (실시간)")
        fig.tight_layout()

    print("🎙  녹음 시작 — 말해보세요!  (Ctrl+C 종료)\n")
    try:
        with sd.InputStream(samplerate=sr, channels=1,
                            blocksize=hop_len, callback=audio_callback):
            while True:
                buffer = np.concatenate([buffer, audio_q.get()])
                if len(buffer) < window_len:
                    continue
                window = buffer[-window_len:]
                buffer = buffer[-(window_len - hop_len):]

                mel = waveform_to_mel(window, sr)
                if spec_artist is not None:
                    import matplotlib.pyplot as plt
                    spec_artist.set_data(mel)
                    plt.pause(0.001)

                if float(np.sqrt(np.mean(window ** 2))) < SILENCE_RMS:
                    print("· · ·  (조용함)            ", end="\r")
                    continue

                x = mel_to_tensor(mel).unsqueeze(0).to(device)
                with torch.no_grad():
                    probs = torch.softmax(model(x), dim=-1)[0].cpu()
                top = int(probs.argmax())
                print(f"감정: {labels[top]:<10} {conf_bar(float(probs[top]))} "
                      f"{float(probs[top])*100:5.1f}%        ")
    except KeyboardInterrupt:
        print("\n종료합니다.")


if __name__ == "__main__":
    main()

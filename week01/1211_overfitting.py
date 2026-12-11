# 12/11 과적합을 막는 방법 — 핵심 명령어부터
# 실행: python week01/1211_overfitting.py
#
# [핵심 명령어]
#   1. nn.Dropout(p=0.5)          학습할 때 뉴런의 p만큼을 무작위로 끔
#                                 (model.eval() 이면 전부 사용)
#   2. weight_decay=1e-4          L2 정규화. 옵티마이저에 가중치 제곱 페널티를 더함
#                                 (l1 정규화는 직접 손실에 더해야 함)
#   3. nn.BatchNorm1d(64)         층에 들어오는 값을 미니배치 단위로
#                                 평균 0, 표준편차 1 로 맞춤
#   4. model.train() / model.eval()   학습 모드 / 추론 모드 전환
#                                 (Dropout·BatchNorm 이 두 모드에서 다르게 동작)
#   5. Early Stopping             검증 손실이 patience 번 연속 안 줄면 학습을 멈춤
#
# [한 줄 구분]
#   Regularization (L1·L2·Dropout)      = 과적합을 막는 기법
#   Normalization  (StandardScaler·BatchNorm) = 값의 분포를 맞추는 것


# ── 1. 과적합은 '검증 손실'로 알아챈다 ──────────────────────────
# 학습 손실은 계속 줄어드는데 검증 손실이 다시 커지면 과적합이다.
train_loss = [0.90, 0.62, 0.41, 0.30, 0.22, 0.17, 0.13]
val_loss = [0.95, 0.66, 0.48, 0.44, 0.47, 0.55, 0.66]

best_epoch = val_loss.index(min(val_loss)) + 1
print("에포크  학습손실  검증손실")
for epoch, (tr, va) in enumerate(zip(train_loss, val_loss), start=1):
    mark = "  <-- 검증 손실 최저" if epoch == best_epoch else ""
    print(f"{epoch:>4}   {tr:>6.2f}   {va:>6.2f}{mark}")
print(f"→ {best_epoch} 에포크부터 검증 손실이 커지니까 거기서 과적합이 시작된 것\n")


# ── 2. Early Stopping: 안 좋아지면 그만 학습하기 ────────────────
def early_stop_epoch(val_loss, patience=2):
    """검증 손실이 patience 번 연속 줄지 않으면 멈출 에포크를 돌려준다."""
    best = float("inf")
    wait = 0
    for epoch, loss in enumerate(val_loss, start=1):
        if loss < best:
            best = loss
            wait = 0
        else:
            wait += 1
        if wait >= patience:
            return epoch
    return None  # 끝까지 좋아졌으면 멈출 필요 없음


stop = early_stop_epoch(val_loss, patience=2)
print(f"patience=2 라면 {stop} 에포크에서 학습을 멈춥니다\n")


# ── 3. PyTorch 모델에 정규화 도구 붙이기 ───────────────────────
# Dropout + BatchNorm 은 층 사이에 넣고, L2 정규화는 옵티마이저에 넣는다.
try:
    import torch
    from torch import nn, optim
except ImportError:  # PyTorch 가 없는 컴퓨터에서도 이 파일이 끝까지 실행되도록
    torch = None

if torch is None:
    print("PyTorch 가 없어서 모델 예제는 건너뜁니다. (설치: pip install torch)")
else:
    model = nn.Sequential(
        nn.Linear(10, 64),
        nn.BatchNorm1d(64),  # 입력 분포를 미니배치 단위로 맞춤
        nn.ReLU(),
        nn.Dropout(0.5),  # 학습할 때 뉴런 절반을 끔
        nn.Linear(64, 1),
    )

    # weight_decay 가 L2 정규화(lambda) 역할
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    x = torch.randn(8, 10)  # 가짜 입력 8개

    model.train()  # 학습 모드: Dropout 켜짐 → 같은 입력도 결과가 매번 달라짐
    y1, y2 = model(x), model(x)
    print("train 모드: 두 번 계산이 똑같은가?", torch.allclose(y1, y2))

    model.eval()  # 추론 모드: Dropout 꺼짐 → 같은 입력이면 같은 결과
    y3, y4 = model(x), model(x)
    print("eval  모드: 두 번 계산이 똑같은가?", torch.allclose(y3, y4))

    print("옵티마이저:", optimizer.__class__.__name__,
          "| weight_decay =", optimizer.param_groups[0]["weight_decay"])


# ── 오늘 확인문제 5개 → 한 줄 정리 ─────────────────────────────
# 과적합        학습 손실은 줄고 검증 손실은 다시 커지는 상태. 검증 손실을 꼭 같이 본다
# L2 정규화     가중치 제곱에 페널티(weight_decay) → 가중치를 작게 유지
# L1 정규화     가중치 절댓값에 페널티 → 일부 가중치가 0 이 됨 (희소)
# Dropout       학습할 때만 뉴런을 무작위로 끔. 추론 때는 전부 사용. 보통 0.2 ~ 0.5
# BatchNorm     층 입력을 미니배치 단위로 정규화. 표준화(StandardScaler)의 신경망 버전
# 도구 선택     점수 차이가 크면 모델을 키우지 말고 Dropout·L2·데이터 추가를 먼저

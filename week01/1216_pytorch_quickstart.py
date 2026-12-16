# 12/16 PyTorch 최소 작동 빠른 정리 — 핵심 명령어부터
# 실행: python week01/1216_pytorch_quickstart.py
#      (PyTorch 필요: pip install torch)
#
# [핵심 명령어 — 이 다섯 가지만 알면 학습이 돈다]
#   1. 텐서 만들기   t = torch.arange(0, 12, dtype=torch.float32).view(3, 4)
#   2. 모델 정의     class Net(nn.Module):
#                        def __init__(self):  self.fc = nn.Linear(1, 1)
#                        def forward(self, x): return self.fc(x)     # x @ W + b
#   3. 손실함수      loss_fn = nn.MSELoss()
#   4. 옵티마이저    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
#   5. 학습 4단계    optimizer.zero_grad() → forward → loss.backward() → optimizer.step()
#
# [한 줄 구분]
#   view·reshape  = 원소는 그대로, 모양만 바꾼다 (원소 수가 같아야 함)
#   nn.Module     = 모델의 뼈대. forward()에 계산 순서를 적는다
#   zero_grad     = 지난 기울기 지우기 → backward = 기울기 계산 → step = 가중치 수정

try:
    import torch
    from torch import nn
except ImportError:  # PyTorch가 없는 컴퓨터에서도 파일이 끝까지 실행되도록
    torch = None

if torch is None:
    print("PyTorch가 없어서 실습은 건너뜁니다. (설치: pip install torch)")
else:
    torch.manual_seed(42)  # 결과를 실행마다 같게 고정

    # ── 1. 텐서 만들고 모양 바꾸기 ──────────────────────────────
    t = torch.arange(0, 12, dtype=torch.float32)   # 0~11, float32 1차원 (12,)
    t = t.view(3, 4)                               # 모양만 (3, 4) 로. 원소는 그대로
    print("t =\n", t)
    print(f"shape: {tuple(t.shape)}  →  reshape(2, 6): {tuple(t.reshape(2, 6).shape)}\n")

    # ── 2. 가장 작은 신경망: nn.Linear(1, 1) 하나 ───────────────
    # 목표: y = 2x + 1. 데이터로 주고 w·b를 모델이 스스로 찾게 한다.
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(1, 1)    # 입력 1개 → 출력 1개 (가중치 w, 편향 b)

        def forward(self, x):
            return self.fc(x)            # x @ W + b

    model = Net()
    x = torch.tensor([[0.0], [1.0], [2.0], [3.0]])   # 모양 (4, 1)
    y = 2.0 * x + 1.0                                 # 정답

    loss_fn = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

    # ── 3. 학습 3스텝: zero_grad → forward → backward → step ────
    print("학습 전 loss:", round(loss_fn(model(x), y).item(), 4))
    for step in range(1, 4):
        optimizer.zero_grad()        # ① 지난 기울기 지우기
        pred = model(x)              # ② forward: 예측
        loss = loss_fn(pred, y)      #    손실 계산
        loss.backward()              # ③ backward: 기울기 계산
        optimizer.step()             # ④ step: 가중치 수정
        print(f"step {step}: loss = {loss.item():.4f}")

    w, b = model.fc.weight.item(), model.fc.bias.item()
    print(f"\n학습 후 loss = {loss_fn(model(x), y).item():.4f}")
    print(f"찾은 관계: y = {w:.2f}x + {b:.2f}   (목표: y = 2x + 1)")

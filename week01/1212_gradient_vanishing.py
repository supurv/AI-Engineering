# 12/12 기울기 소실 (Vanishing Gradient) — Sigmoid vs ReLU — 핵심 명령어부터
# 실행: python week01/1212_gradient_vanishing.py
#      (PyTorch 필요: pip install torch)
#
# [핵심 명령어]
#   1. nn.Sigmoid()                        출력을 0 ~ 1 로 누름. 미분 최댓값이 0.25 뿐
#   2. nn.ReLU()                           음수는 0, 양수는 그대로. 양수 구간 미분이 1
#   3. nn.init.kaiming_normal_(w, nonlinearity="relu")
#                                          ReLU 용 초기화(He 초기화). 분산을 지켜 줌
#   4. nn.BatchNorm1d(64)                  층 입력을 미니배치 단위로 정규화 → 기울기 부활
#   5. param.grad.abs().mean().item()      한 층 가중치 기울기의 평균 크기 = 층별로 비교


# ── 1. 왜 깊은 Sigmoid 망에서 기울기가 사라지나 ─────────────────
# 역전파는 출력에서 입력으로 가며 '각 층의 미분값'을 계속 곱한다(연쇄 법칙).
#
#   Sigmoid:  σ'(z) 의 최댓값이 0.25 (z = 0 일 때). 보통은 그보다 훨씬 작다.
#             20층이면 0.25 ** 20 ≈ 9e-13. 여기에 가중치까지 곱해지므로
#             입력층 근처 기울기는 사실상 0 이 된다 → 학습이 안 된다.
#   ReLU:     양수 구간의 미분이 정확히 1. 곱해도 크기가 줄지 않는다.
#             (음수 구간은 0 이라 '죽은 ReLU' 문제는 따로 생긴다)
#
#   한 줄: Sigmoid 는 층마다 0.25 이하를 곱하고, ReLU 는 1을 곱한다.
#          깊어질수록 차이가 (0.25)^n 대 (1)^n 로 벌어진다.


# ── 2. 20층 신경망을 두 가지로 만들어 기울기를 재 보자 ─────────
try:
    import torch
    import torch.nn.functional as F
    from torch import nn
except ImportError:  # PyTorch 가 없는 컴퓨터에서도 파일이 끝까지 실행되도록
    torch = None

if torch is None:
    print("PyTorch 가 없어서 실험은 건너뜁니다. (설치: pip install torch)")
else:
    torch.manual_seed(0)  # 두 모델이 같은 입력·같은 정답을 쓰도록 고정
    IN_DIM, WIDTH, DEPTH, BATCH = 32, 64, 20, 64

    class DeepMLP(nn.Module):
        """입력층 → 은닉층 DEPTH 개 → 출력층 1개짜리 아주 단순한 MLP."""

        def __init__(self, activation, depth=DEPTH, he_init=False):
            super().__init__()
            blocks, prev = [], IN_DIM
            for _ in range(depth):
                lin = nn.Linear(prev, WIDTH)
                if he_init:
                    # ReLU 는 절반을 0으로 보내므로 분산이 작아진다.
                    # He 초기화는 그만큼 가중치를 크게 잡아 분산을 지켜 준다.
                    nn.init.kaiming_normal_(lin.weight, nonlinearity="relu")
                    nn.init.zeros_(lin.bias)
                blocks += [lin, activation()]
                prev = WIDTH
            self.hidden = nn.Sequential(*blocks)
            self.out = nn.Linear(prev, 1)
            # 기울기를 재려고 Linear 층만 따로 들고 있는다
            self.linears = [m for m in self.hidden if isinstance(m, nn.Linear)]

        def forward(self, x):
            return self.out(self.hidden(x))

    def layer_grad(model, x, y):
        """1회 순전파 + backward 후 (입력층 근처 1층, 출력층 근처 20층) 기울기 크기."""
        model.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model(x), y)
        loss.backward()
        first = model.linears[0].weight.grad.abs().mean().item()   # 1층
        last = model.linears[-1].weight.grad.abs().mean().item()   # 20층
        return loss.item(), first, last

    x = torch.randn(BATCH, IN_DIM)
    y = torch.randint(0, 2, (BATCH, 1)).float()

    runs = [
        ("Sigmoid 20층", lambda: DeepMLP(nn.Sigmoid)),
        ("ReLU 20층 + He 초기화", lambda: DeepMLP(nn.ReLU, he_init=True)),
        ("Sigmoid 20층 + BatchNorm",
         lambda: DeepMLP(lambda: nn.Sequential(nn.BatchNorm1d(WIDTH), nn.Sigmoid()))),
    ]

    def pad(text, width):
        """한글이 두 칸을 차지해도 표가 반듯하게 보이도록 칸을 채운다."""
        import unicodedata
        w = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)
        return text + " " * max(0, width - w)

    print(pad("모델", 30) + pad("손실", 10) + pad("1층 기울기", 16)
          + pad("20층 기울기", 16) + "1층/20층")
    print("-" * 84)
    result = {}
    for name, make in runs:
        model = make()
        loss, g1, g20 = layer_grad(model, x, y)
        result[name] = (loss, g1, g20)
        ratio = g1 / g20 if g20 else float("nan")
        print(pad(name, 30) + pad(f"{loss:.4f}", 10) + pad(f"{g1:.3e}", 16)
              + pad(f"{g20:.3e}", 16) + f"{ratio:.2e}")

    print()
    g1_sig = result["Sigmoid 20층"][1]
    g1_relu = result["ReLU 20층 + He 초기화"][1]
    g1_bn = result["Sigmoid 20층 + BatchNorm"][1]
    print(f"→ Sigmoid 1층 기울기 {g1_sig:.3e} vs ReLU 1층 기울기 {g1_relu:.3e}")
    if g1_sig == 0.0:
        print("   Sigmoid 쪽은 float 으로 표현이 안 될 만큼 작아 0 으로 언더플로 됐다.")
    times = g1_relu / g1_sig if g1_sig else float("inf")
    print(f"   ReLU 는 Sigmoid 의 약 {times:.1e} 배 — 입력층까지 기울기가 살아 있다.")
    print(f"→ BatchNorm 을 넣으면 Sigmoid 도 1층 {g1_bn:.3e} 로 기울기가 되살아난다.")
    print("   (층마다 값을 다시 펴 주니까 미분이 0.25 밑으로 계속 곱해지지 않는다)")
    print("→ 결론: 깊은 망에서는 Sigmoid 대신 ReLU(+He 초기화), 필요하면 BatchNorm.")


# ── 오늘 확인문제 5개 → 한 줄 정리 ─────────────────────────────
# 기울기 소실   역전파에서 층마다 미분값을 곱하는데 그 값이 1보다 작으면 깊을수록 0 으로
# Sigmoid        미분 최댓값 0.25 → 20층이면 0.25^20. 입력층 근처는 학습이 멈춘다
# ReLU           양수 구간 미분 1 → 깊어도 기울기가 줄지 않는다. 음수는 0(죽은 ReLU)
# He 초기화      ReLU 용. kaiming_normal_(w, nonlinearity="relu") 로 분산을 맞춤
# BatchNorm      층 입력을 정규화해 기울기를 되살림. Sigmoid 여도 어느 정도 해결된다
# 확인법         param.grad.abs().mean().item() 을 층별로 찍어 1층과 20층을 비교

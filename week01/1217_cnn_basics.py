# 12/17 CNN 기초 — 핵심 명령어·공식부터
# 실행: python week01/1217_cnn_basics.py
#      (PyTorch 필요: pip install torch)
#
# [핵심 명령어 — CNN 블록은 이 세 층의 반복]
#   1. 합성곱    nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1)
#   2. 활성화    nn.ReLU()        → 음수는 0, 양수는 그대로
#   3. 풀링      nn.MaxPool2d(2)  → 2×2 영역에서 가장 큰 값만 남김 (높이·너비 절반)
#
# [출력 크기 공식]
#   출력 = (입력 + 2×Padding - 필터) // Stride + 1
#   32×32, 3×3 필터, Padding 1  → (32 + 2 - 3) // 1 + 1 = 32   (크기 유지)
#   32×32, MaxPool2d(2)         → (32 - 2) // 2 + 1 = 16       (절반)
#
# [가중치 수 비교 — 왜 CNN 인가]
#   완전 연결층(MLP): 높이 × 너비 × 채널 × 뉴런     → 이미지가 커지면 폭발
#   합성곱층(CNN)    : 필터높이 × 필터너비 × 채널 × 필터 수 → 이미지 크기와 무관
#   MLP 뉴런 1,000개: 32×32×3 = 3,072,000개 / 64×64×3 = 12,288,000개 (2배 크기 → 4배)
#   CNN 3×3 필터 64개: 3×3×3×64 = 1,728개 (이미지가 커져도 그대로)
#
# [한 줄 구분]
#   지역성(Local Connectivity) = 필터가 한 번에 작은 영역만 본다
#   가중치 공유(Weight Sharing) = 같은 필터를 모든 위치에 옮겨 가며 쓴다

try:
    import torch
    from torch import nn
except ImportError:  # PyTorch가 없는 컴퓨터에서도 파일이 끝까지 실행되도록
    torch = None


def output_size(input_size, kernel_size, stride=1, padding=0):
    """합성곱·풀링을 지난 뒤의 높이(너비) 크기."""
    return (input_size + 2 * padding - kernel_size) // stride + 1


def linear_weights(height, width, channels, n_neurons):
    """이미지를 한 줄로 펴서 완전 연결층에 넣을 때의 가중치 수 (편향 제외)."""
    return height * width * channels * n_neurons


def conv_weights(kernel_size, channels, n_filters):
    """합성곱 층의 가중치 수 (편향 제외) — 이미지 크기와 관계없다."""
    return kernel_size * kernel_size * channels * n_filters


if torch is None:
    print("PyTorch가 없어서 실습은 건너뜁니다. (설치: pip install torch)\n")
    print("출력 크기 = (입력 + 2×Padding - 필터) // Stride + 1")
    print("  32×32, 3×3, Padding 1 →", output_size(32, 3, 1, 1))
    print("  32×32, MaxPool2d(2)   →", output_size(32, 2, 2))
    print("\n가중치 수")
    print(f"  MLP 32×32×3 → 뉴런 1,000개: {linear_weights(32, 32, 3, 1000):,}개")
    print(f"  MLP 64×64×3 → 뉴런 1,000개: {linear_weights(64, 64, 3, 1000):,}개")
    print(f"  CNN 3×3 필터 64개          : {conv_weights(3, 3, 64):,}개")
    print("\nCNN 블록: nn.Conv2d → nn.ReLU → nn.MaxPool2d")
else:
    torch.manual_seed(0)  # 결과를 실행마다 같게 고정

    # ── 1. 같은 이미지를 MLP와 CNN에 넣으면 가중치가 몇 개? ──────────
    print("① MLP vs CNN 가중치 수 (편향 제외)")
    for height, width in [(32, 32), (64, 64)]:
        mlp = linear_weights(height, width, 3, 1000)
        cnn = conv_weights(3, 3, 64)
        print(f"  {height}×{width} 컬러 이미지 → MLP(뉴런 1,000): {mlp:,}개 / CNN(3×3, 64개): {cnn:,}개")

    # ── 2. Conv → ReLU → MaxPool을 통과하며 텐서 모양 보기 ───────────
    print("\n② Conv2d → ReLU → MaxPool2d 통과 (입력: 배치 1장, 3채널, 32×32)")
    model = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1),  # 패턴 16종 검출, 크기 유지
        nn.ReLU(),                                   # 음수 → 0
        nn.MaxPool2d(2),                             # 32 → 16
        nn.Conv2d(16, 32, kernel_size=3, padding=1),  # 16채널 → 32채널
        nn.ReLU(),
        nn.MaxPool2d(2),                             # 16 → 8
        nn.Flatten(),                                # (1, 32, 8, 8) → (1, 2048)
        nn.Linear(32 * 8 * 8, 10),                   # 10개 클래스 점수
    )

    x = torch.randn(1, 3, 32, 32)
    print(f"  입력       : {tuple(x.shape)}")
    for layer in model:
        x = layer(x)
        print(f"  {type(layer).__name__:<10}: {tuple(x.shape)}")

    params = sum(p.numel() for p in model.parameters())
    # conv(3→16): 3*3*3*16+16, conv(16→32): 3*3*16*32+32, linear: 2048*10+10
    print(f"\n  전체 파라미터: {params:,}개  (합성곱 {3*3*3*16+16:,} + {3*3*16*32+32:,}, Linear {2048*10+10:,})")

    # ── 3. 공식 확인: 224×224가 풀링 5번에 7×7이 되는지 ──────────────
    sizes, size = [224], 224
    for _ in range(5):
        size = output_size(size, 2, 2)
        sizes.append(size)
    print("\n③ 2×2 풀링 5번: ", sizes, " (VGG에서 본 224 → 7)")

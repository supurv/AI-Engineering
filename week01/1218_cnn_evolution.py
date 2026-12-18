# 12/18 CNN 모델의 발전 과정 — 다섯 모델의 ① 구조 ② 등장 이유
# 실행: python week01/1218_cnn_evolution.py   (PyTorch 필요: pip install torch)
#
# [핵심 명령어 — 모델마다 '딱 한 가지'가 바뀐다]
#   1. LeNet(1998)     Conv2d → Tanh    → AvgPool2d → Linear      5층
#   2. AlexNet(2012)   Conv2d → ReLU    → MaxPool2d + Dropout     8층, GPU 2대
#   3. VGG(2014)       3×3 Conv 반복    → MaxPool2d 로 절반씩     16~19층
#   4. GoogLeNet(2014) 1×1 Conv 로 채널 축소 → torch.cat(dim=1)   22층
#   5. ResNet(2015)    out = F(x) + x   (Skip Connection)         152층
#
# [등장 이유 — 기존 한계 → 무엇을 개선했나]
#   LeNet     합성곱으로 이미지를 훑는 구조를 처음 완성 (Tanh + 평균 풀링)
#   AlexNet   깊은 망이 안 학습되던 문제 → ReLU(기울기 소실 해결)·Dropout·GPU
#   VGG       "얼마나 깊게?" → 3×3만 반복해도 깊을수록 좋다 (2층 3×3 = 1층 5×5, 파라미터 28%↓)
#   GoogLeNet 깊이만 늘리면 파라미터 폭발 → 크기 다른 필터를 한 층에 모으고 1×1 로 채널 축소
#   ResNet    56층이 20층보다 오히려 나쁨(퇴화 문제) → Skip Connection 으로 '항등'을 최소 보장
#   이후: YOLO = 물체 위치+분류를 한 번에 / U-Net = 픽셀마다 클래스(분할)
#   
#   성능이 잘 안 나오는데 데이터 문제인지 모델 문제인지 모르겠다?
#   모델 문제라면 데이터를 100정도로 세팅하고 오버피팅이 되는지 확인하기
#   오버피팅이 안 된다면 모델 문제다

try:
    import torch
    from torch import nn
except ImportError:  # PyTorch가 없는 컴퓨터에서도 파일이 끝까지 실행되도록
    torch = None


def count_params(module):
    """모델(또는 층)의 파라미터 수 — 편향 포함."""
    return sum(p.numel() for p in module.parameters())


if torch is None:
    print("PyTorch가 없어서 실습은 건너뜁니다. (설치: pip install torch)\n")
    print("① VGG: 5×5 한 층 vs 3×3 두 층 (64채널)")
    print(f"   {5 * 5 * 64 * 64:,}개 vs {3 * 3 * 64 * 64 * 2:,}개 → 3×3 두 층이 28% 적다")
    print("② GoogLeNet: 5×5 앞 1×1 축소 (192 → 16 → 32)")
    print(f"   {(192 * 5 * 5 * 32) + 32:,}개 → {(192 * 16 + 16) + (16 * 5 * 5 * 32 + 32):,}개 (약 1/10)")
    print("③ ResNet: out = F(x) + x — 모양이 같아야 더할 수 있다")
else:
    torch.manual_seed(0)  # 결과를 실행마다 같게 고정

    # ① LeNet-5 구조: 32×32 → 6@28 → 6@14 → 16@10 → 16@5 → FC 400→120→84→10
    # ② 이유: 합성곱+풀링 반복 뒤 완전 연결로 분류 — 지금 CNN의 뼈대
    class LeNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 6, 5), nn.Tanh(), nn.AvgPool2d(2),
                nn.Conv2d(6, 16, 5), nn.Tanh(), nn.AvgPool2d(2))
            self.classifier = nn.Sequential(
                nn.Flatten(), nn.Linear(400, 120), nn.Tanh(),
                nn.Linear(120, 84), nn.Tanh(), nn.Linear(84, 10))

        def forward(self, x):
            return self.classifier(self.features(x))

    lenet = LeNet()
    print("① LeNet-5 (1998 · 5층) — 합성곱+풀링 반복 뒤 완전 연결로 분류")
    print(f"   (1,1,32,32) → {tuple(lenet(torch.randn(1, 1, 32, 32)).shape)}, "
          f"파라미터 {count_params(lenet):,}개")

    # ① AlexNet 구조: Conv 5층(11×11·5×5·3×3×3) + MaxPool + FC 3층 = 8층, 224→256@6×6
    # ② 이유: Sigmoid/Tanh 의 기울기 소실 → ReLU, 과적합 → Dropout, 느린 학습 → GPU 2대
    alex = nn.Sequential(
        nn.Conv2d(3, 96, 11, 4, 2), nn.ReLU(), nn.MaxPool2d(3, 2),
        nn.Conv2d(96, 256, 5, padding=2), nn.ReLU(), nn.MaxPool2d(3, 2),
        nn.Conv2d(256, 384, 3, padding=1), nn.ReLU(),
        nn.Conv2d(384, 384, 3, padding=1), nn.ReLU(),
        nn.Conv2d(384, 256, 3, padding=1), nn.ReLU(), nn.MaxPool2d(3, 2),
        nn.Flatten(), nn.Dropout(0.5), nn.Linear(256 * 6 * 6, 4096), nn.ReLU(),
        nn.Dropout(0.5), nn.Linear(4096, 4096), nn.ReLU(), nn.Linear(4096, 1000))
    total = count_params(alex)
    fc = (256 * 6 * 6 * 4096 + 4096) + (4096 * 4096 + 4096) + (4096 * 1000 + 1000)
    print("\n② AlexNet (2012 · 8층) — ReLU·Dropout·GPU 로 깊은 망을 학습시킨 첫 모델")
    print(f"   파라미터 {total:,}개 중 FC 3개가 {fc:,}개 ({fc / total:.0%}) — VGG가 줄이려던 곳")

    # ① VGG 구조: 3×3 Conv+ReLU 2~3번 → MaxPool 로 절반, 이 블록 5개 (16/19층)
    # ② 이유: 필터를 3×3 하나로 통일. 3×3 두 층은 5×5 한 층과 같은 영역을 보면서
    #         파라미터 18 vs 25, ReLU 가 한 번 더 들어가 비선형성이 늘어난다
    def vgg_block(in_ch, out_ch, n_convs):
        layers = []
        for _ in range(n_convs):
            layers += [nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.ReLU()]
            in_ch = out_ch
        return nn.Sequential(*layers, nn.MaxPool2d(2))

    block = vgg_block(3, 64, 2)
    conv5 = nn.Conv2d(64, 64, 5, padding=2)
    conv3x2 = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
                            nn.Conv2d(64, 64, 3, padding=1))
    print("\n③ VGG (2014 · 16~19층) — 3×3 합성곱만 반복해서 깊게 쌓기")
    print(f"   첫 블록: (1,3,224,224) → {tuple(block(torch.randn(1, 3, 224, 224)).shape)}")
    print(f"   5×5 한 층 {count_params(conv5):,}개 vs 3×3 두 층 {count_params(conv3x2):,}개 "
          f"→ 같은 5×5 영역, 파라미터 28%↓")

    # ① GoogLeNet 구조: 한 입력을 1×1·3×3·5×5·MaxPool 네 갈래로 처리 → 채널 방향으로 이어 붙임
    # ② 이유: VGG는 1억 3,800만 개 파라미터. 크기가 다른 패턴을 한 층에서 같이 보고,
    #         3×3·5×5 앞에 1×1 을 두어 채널을 줄여 계산량·파라미터를 1/20 로
    class Inception(nn.Module):
        def __init__(self, in_ch):
            super().__init__()
            self.b1 = nn.Sequential(nn.Conv2d(in_ch, 64, 1), nn.ReLU())
            self.b2 = nn.Sequential(nn.Conv2d(in_ch, 96, 1), nn.ReLU(),
                                    nn.Conv2d(96, 128, 3, padding=1), nn.ReLU())
            self.b3 = nn.Sequential(nn.Conv2d(in_ch, 16, 1), nn.ReLU(),
                                    nn.Conv2d(16, 32, 5, padding=2), nn.ReLU())
            self.b4 = nn.Sequential(nn.MaxPool2d(3, 1, 1), nn.Conv2d(in_ch, 32, 1), nn.ReLU())

        def forward(self, x):
            return torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)

    inc = Inception(192)
    direct = nn.Conv2d(192, 32, 5, padding=2)
    reduced = nn.Sequential(nn.Conv2d(192, 16, 1), nn.ReLU(), nn.Conv2d(16, 32, 5, padding=2))
    print("\n④ GoogLeNet (2014 · 22층) — 크기가 다른 필터를 한 층에, 1×1 로 채널 축소")
    print(f"   네 갈래 cat(dim=1): (1,192,28,28) → {tuple(inc(torch.randn(1, 192, 28, 28)).shape)}"
          f" (64+128+32+32=256채널)")
    print(f"   5×5 앞 1×1 축소: {count_params(direct):,}개 → {count_params(reduced):,}개 (약 1/10)")

    # ① ResNet 구조: Conv 2개(BatchNorm 포함)를 지난 F(x) 에 블록 입력 x 를 더한다 → 152층
    # ② 이유: 층이 깊으면 학습 데이터에서도 오류가 커지는 '퇴화 문제'.
    #         Skip Connection 이 있으면 F(x)≈0 만 배우면 되어 최소한 항등이 보장된다
    class ResidualBlock(nn.Module):
        def __init__(self, ch):
            super().__init__()
            self.body = nn.Sequential(
                nn.Conv2d(ch, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU(),
                nn.Conv2d(ch, ch, 3, padding=1), nn.BatchNorm2d(ch))
            self.relu = nn.ReLU()

        def forward(self, x):
            return self.relu(self.body(x) + x)  # ← Skip Connection

    res = ResidualBlock(64)
    x = torch.randn(1, 64, 56, 56)
    print("\n⑤ ResNet (2015 · 152층) — out = F(x) + x 로 퇴화 문제 해결")
    print(f"   입력 {tuple(x.shape)} → 출력 {tuple(res(x).shape)} (더하려면 모양이 같아야 한다)")
    with torch.no_grad():  # F(x) 를 0 으로 만들면 출력 = ReLU(x) → 층을 더해도 '항등'이 최소값
        res.body[0].weight.zero_(); res.body[0].bias.zero_()
        res.body[3].weight.zero_(); res.body[3].bias.zero_()
        print(f"   F(x)=0 으로 두면 출력 == ReLU(x): {bool((res(x) == torch.relu(x)).all())}")

    # 모델 비교: 깊이 = 가중치가 있는 층의 개수
    print("\n[모델 비교]")
    print("   모델        연도   깊이       주요 특징")
    print("   LeNet-5     1998   5층        합성곱+풀링 반복 (Tanh·평균 풀링)")
    print("   AlexNet     2012   8층        ReLU·Dropout·GPU 학습")
    print("   VGG         2014   16~19층    3×3 필터만 반복")
    print("   GoogLeNet   2014   22층       Inception 모듈(1×1·3×3·5×5 네 갈래), 1×1 합성곱")
    print("   ResNet      2015   152층      Skip Connection (out = F(x) + x)")
    print("   이후: YOLO = 물체 위치+분류를 한 번에 / U-Net = 픽셀마다 클래스(분할)")

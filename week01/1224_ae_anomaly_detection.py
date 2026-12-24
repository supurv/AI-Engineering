# 12/24 Denoising AutoEncoder & AutoEncoder 이상 탐지 — 어제 개념을 실전 응용 2개로
# 실행: python week01/1224_ae_anomaly_detection.py   (PyTorch 필요: pip install torch)
#
# [어제(12/23)와의 차이]
#   어제 1223_autoencoder.py : AutoEncoder 원리와 변형 4종(기본·Denoising·Sparse·VAE)의 구조·비교 개념판
#   오늘 1224(이 파일)       : 그중 2개를 확인문제로 직접 구현
#     ① L04 Denoising AE — Gaussian 대신 Salt-and-Pepper 노이즈
#        add_noise로 픽셀 20%를 0(검은 점)/1(흰 점)으로 만든 noisy_images를 넣고, 정답은 clean images
#        평가는 MSE 손실 + PSNR(화질, dB — 클수록 원본에 가깝다)
#     ② L05 AE 이상 탐지 — 정상 데이터(칫솔)만 학습
#        정상만 학습 → pixel_errors(채널 평균 오차 지도) → 블록 최댓값 anomaly_scores
#        → 정상 학습 점수의 95% 분위수 torch.quantile(train_scores, 0.95)를 threshold로 결함 판정
#
# [오타 수정]
#   L04 노트북 train_one_epoch의 `loss = loss_fn(o imagesutputs,)`
#     → `loss = loss_fn(outputs, images)` 로 바로잡음 (모델 출력 outputs vs 원본 images)
#
# [파이프라인 단계별 요약]
#   구분  단계             입출력                        역할
#   L04   add_noise        images → noisy_images         rand<0.1 → 0, rand>0.9 → 1 (amount=0.2)
#   L04   인코더           (1,28,28) → (64,7,7)          Conv2d(stride=2) ×2
#   L04   디코더           (64,7,7) → (1,28,28)          ConvTranspose2d(64→32→1) ×2 + Sigmoid
#   L04   손실             loss_fn(outputs, images)      노이즈 입력 → 원본 정답 (MSE)
#   L04   psnr             images, targets → dB          10·log10(1/MSE), 노이즈 10.76dB → 복원 21.23dB
#   L05   데이터           good만 학습(60장)             is_normal = labels == class_names.index("good")
#   L05   AutoEncoder      (3,128,128) → z(64) → 출력     Conv2d×4 → Flatten → Linear(8192→64) → Linear → view → ConvTranspose×4
#   L05   pixel_errors     (N,3,128,128) → (N,1,128,128)  제곱오차를 채널(dim=1) 평균, keepdim=True
#   L05   anomaly_scores   (N,1,128,128) → (N,)           avg_pool2d(8) 블록 → amax(dim=(1,2,3))
#   L05   threshold        train_scores → 값 하나          torch.quantile(train_scores, 0.95)
#   L05   판정             test_scores > threshold        오탐 0.0%, 이상 탐지 80.0%
#
# ※ 아래 실행 예제는 빠르게 돌도록 작은 더미 데이터(흑백 28×28 / 32×32)와 작은 모델을 쓴다.
#   구조와 함수 이름은 노트북과 같고, 숫자만 줄였다 (실제 L05는 128×128, 잠재 벡터 64).
#   더미 실행 결과: PSNR 10.40dB → 복원 23.95dB · 이상 점수 정상 0.0185 / 이상 0.2016 (탐지 100%).

try:
    import torch
    from torch import nn
    import torch.nn.functional as F
except ImportError:  # PyTorch가 없는 컴퓨터에서도 파일이 끝까지 실행되도록
    torch = None


if torch is None:
    print("PyTorch가 없어서 실습은 건너뜁니다. (설치: pip install torch)\n")
    print("① L04 Denoising AE")
    print("   add_noise(images, amount=0.2): rand<0.1 → 0(검은 점), rand>0.9 → 1(흰 점)")
    print("   DenoisingAutoEncoder: Conv2d(1→32→64, stride=2) → (64,7,7) → ConvTranspose2d(64→32→1) → Sigmoid")
    print("   loss = loss_fn(model(noisy_images), images)   ← 입력은 노이즈, 정답은 원본")
    print("   psnr = 10 * log10(1 / mse)   (노이즈 10.76dB → 복원 21.23dB)")
    print("② L05 AutoEncoder 이상 탐지")
    print("   정상(good)만 학습 → pixel_errors = ((출력-입력)**2).mean(dim=1, keepdim=True)")
    print("   anomaly_scores = avg_pool2d(kernel 8).amax(dim=(1,2,3))")
    print("   threshold = torch.quantile(train_scores, 0.95) → test_scores > threshold 면 이상")
else:
    torch.manual_seed(0)  # 결과를 실행마다 같게 고정

    # ══════════════════════════════════════════════════════════════════
    # ① L04 Denoising AE — Salt-and-Pepper 노이즈를 걷어내 원본 복원
    # ══════════════════════════════════════════════════════════════════
    def add_noise(images, amount=0.2):
        random_values = torch.rand_like(images)           # 픽셀마다 0~1 무작위
        noisy_images = images.clone()
        noisy_images[random_values < amount / 2] = 0      # 하위 10% → 검은 점
        noisy_images[random_values > 1 - amount / 2] = 1  # 상위 10% → 흰 점
        return noisy_images

    # 더미 이미지 16장: 밝은 세로 막대 + 약한 흔들림 (0~1)
    clean = torch.zeros(16, 1, 28, 28)
    clean[:, :, 3:25, 11:17] = 0.9
    clean[:, :, 5:9, 9:19] = 0.5
    clean = (clean + 0.05 * torch.randn_like(clean)).clamp(0, 1)
    noisy = add_noise(clean)
    print(f"① clean {tuple(clean.shape)} → noisy {tuple(noisy.shape)} | "
          f"값이 바뀐 픽셀 {(noisy != clean).float().mean().item() * 100:.1f}%")

    class DenoisingAutoEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(),   # (1,28,28) → (32,14,14)
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), nn.ReLU(),  # → (64,7,7)
            )
            self.decoder = nn.Sequential(
                nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1), nn.ReLU(),
                nn.ConvTranspose2d(32, 1, kernel_size=3, stride=2, padding=1, output_padding=1), nn.Sigmoid(),
            )

        def forward(self, x):
            z = self.encoder(x)                            # 압축 (1,28,28) → (64,7,7)
            return self.decoder(z)                         # 복원 → (1,28,28)

    loss_fn = nn.MSELoss()
    model = DenoisingAutoEncoder()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for epoch in range(1, 201):
        noisy_batch = add_noise(clean)                     # 에폭마다 새 노이즈
        outputs = model(noisy_batch)                       # 입력: 노이즈 낀 이미지
        loss = loss_fn(outputs, clean)                     # ★ 오타 수정: loss_fn(outputs, images) — 정답은 원본
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        if epoch in (1, 100, 200):
            print(f"   epoch {epoch:2d} | train loss {loss.item():.4f}")

    def psnr(images, targets):
        mse = ((images - targets) ** 2).mean()             # 두 이미지의 평균 제곱 오차
        return (10 * torch.log10(1 / mse)).item()          # 클수록 원본에 가까움

    model.eval()
    with torch.no_grad():
        restored = model(noisy)                            # 평가: 노이즈를 새로 더하지 않고 그대로 넣는다
    print(f"   PSNR | 노이즈 이미지 {psnr(noisy, clean):.2f}dB → 복원 {psnr(restored, clean):.2f}dB (높을수록 좋음)")

    # ══════════════════════════════════════════════════════════════════
    # ② L05 AE 이상 탐지 — 정상만 학습하고 복원 오차로 결함 찾기
    # ══════════════════════════════════════════════════════════════════
    def make_normal(n):
        x = torch.zeros(n, 3, 32, 32)
        x[:, :, 6:26, 14:18] = 0.9                         # 세로 막대 = 칫솔 몸통 (항상 같은 위치)
        x[:, :, 4:8, 12:20] = 0.6                          # 머리 부분
        return (x + 0.01 * torch.randn_like(x)).clamp(0, 1)

    def make_defective(n):
        x = make_normal(n)
        for i in range(n):
            r = int(torch.randint(6, 20, (1,)))            # 결함 높이는 무작위
            c = 5 if i % 2 else 22                         # 몸통 옆 왼쪽/오른쪽
            x[i, :, r:r + 5, c:c + 5] = 1.0                # 정상에 없는 밝은 얼룩/찍힘
        return x

    train_images = make_normal(60)                         # 학습은 정상만 (실제 L05는 good 60장)
    test_images = torch.cat([make_normal(12), make_defective(30)])
    is_normal = torch.tensor([True] * 12 + [False] * 30)

    class AutoEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1), nn.ReLU(),    # (3,32,32) → (16,16,16)
                nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(),   # → (32,8,8)
                nn.Flatten(),                                                       # → 2,048
                nn.Linear(32 * 8 * 8, 16),                                          # → 잠재 벡터 16
            )
            self.decoder_linear = nn.Sequential(
                nn.Linear(16, 32 * 8 * 8), nn.ReLU(),                               # 16 → 2,048
            )
            self.decoder_conv = nn.Sequential(
                nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1), nn.ReLU(),
                nn.ConvTranspose2d(16, 3, kernel_size=3, stride=2, padding=1, output_padding=1), nn.Sigmoid(),
            )

        def forward(self, x):
            z = self.encoder(x)
            x = self.decoder_linear(z)
            x = x.view(-1, 32, 8, 8)                       # 2,048개를 (32,8,8)로 (실제 L05는 8,192 → (128,8,8))
            return self.decoder_conv(x)

    model = AutoEncoder()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for epoch in range(1, 301):
        outputs = model(train_images)                      # 정상만 넣는다
        loss = loss_fn(outputs, train_images)              # 정답 = 입력 자신 (라벨 없음)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        if epoch in (1, 100, 200, 300):
            print(f"   epoch {epoch:3d} | train loss {loss.item():.4f}")

    def reconstruct(images):
        model.eval()
        with torch.no_grad():
            return model(images)

    def pixel_errors(images, outputs):
        return ((outputs - images) ** 2).mean(dim=1, keepdim=True)          # 채널 평균 → (N,1,32,32)

    def anomaly_scores(error_maps):
        blocks = F.avg_pool2d(error_maps, kernel_size=8)                    # 32×32 → 4×4 블록 (실제 L05도 kernel 8)
        return blocks.amax(dim=(1, 2, 3))                                   # 이미지마다 가장 큰 블록 오차 하나

    train_outputs = reconstruct(train_images)
    train_scores = anomaly_scores(pixel_errors(train_images, train_outputs))
    threshold = torch.quantile(train_scores, 0.95).item()                   # 정상 점수의 95% 분위수

    test_outputs = reconstruct(test_images)
    test_error_maps = pixel_errors(test_images, test_outputs)
    test_scores = anomaly_scores(test_error_maps)
    predicted_anomaly = test_scores > threshold                             # 기준값보다 크면 이상

    false_alarm = predicted_anomaly[is_normal].float().mean().item()
    detected = predicted_anomaly[~is_normal].float().mean().item()
    print(f"   test_error_maps {tuple(test_error_maps.shape)} → test_scores {tuple(test_scores.shape)}")
    print(f"   평균 점수 | 정상 {test_scores[is_normal].mean():.4f} / 이상 {test_scores[~is_normal].mean():.4f}")
    print(f"   기준값(정상 상위 95%) {threshold:.4f} → 정상 오탐 {false_alarm * 100:.0f}%, 이상 탐지 {detected * 100:.0f}%")

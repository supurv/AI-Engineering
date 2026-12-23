# 12/23 AutoEncoder 기초 — 입력을 압축했다가 다시 만드는 신경망
# 실행: python week01/1223_autoencoder.py   (PyTorch 필요: pip install torch)
#
# [핵심 명령어 — AutoEncoder 만드는 5단계]
#   1. 입력          images (batch, 784)         이미지를 펴서 넣는다. 정답도 images 자신 (라벨 없음 = 자기 지도 학습)
#   2. 인코더 압축   Linear(784,256) → ReLU → Linear(256,32)        → 병목: 가운데를 좁게
#   3. 잠재벡터 z    (batch, 32)                 784개 픽셀 → 복원에 필요한 특징 32개 (약 25분의 1)
#   4. 디코더 복원   Linear(32,256) → ReLU → Linear(256,784) → Sigmoid   출력을 픽셀값 0~1로 맞춤
#   5. 비교 Loss     loss = nn.MSELoss()(x_hat, images)             정답은 labels 가 아니라 입력 자신
#      학습 4단계   loss.backward() → optimizer.step() → optimizer.zero_grad()
#
# [AutoEncoder 한눈에 보기 — 코드는 이 세 줄이 전부]
#   class AutoEncoder(nn.Module):
#       z = self.encoder(x)          # 압축  784 → 256 → 32
#       x_hat = self.decoder(z)      # 복원  32 → 256 → 784
#   loss = nn.MSELoss()(x_hat, x)    # 정답 = 입력 자신 (labels 는 쓰지 않는다)
#
# [오늘 본 변형 비교 — 무엇을 바꾸는가]
#   변형            바꾸는 곳   입력 → 정답                  손실 함수
#   기본 AE         —          x → x                      MSE(x̂, x)
#   Denoising AE    입력       노이즈 더한 x̃ → 원본 x      MSE(x̂, x)  (기본과 같음)
#   Sparse AE       잠재 벡터   x → x                      MSE(x̂, x) + λ·Σ|z|   (L1, 잠재 벡터에)
#   VAE             잠재 공간   x → x (분포에서 뽑아서 복원)   복원 손실 + 분포를 N(0,1)에 가깝게 하는 항(KL)
#
# [변형을 만들 때 바꾸는 포인트]
#   Denoising AE = 구조·손실 그대로, 입력에 노이즈만 더하고 정답은 원본 x
#       · 노이즈: Salt-and-Pepper(픽셀을 0/1로) · Gaussian(정규분포 값 더하기) · Masking(일부 영역 0으로 가리기)
#       · 노이즈는 미니배치마다 새로 만든다 → 같은 원본을 매번 다른 노이즈로 복원 → 노이즈에 덜 민감한 특징 (Dropout 같은 정규화 효과)
#       · 예측할 때는 노이즈를 따로 더하지 않고 사진을 그대로 넣는다 · 학습한 종류의 노이즈를 잘 제거
#   Sparse AE = 잠재 벡터를 크게 두고 손실에 L1 항을 더한다
#       · L_희소 = Σ|z_j| (L1 정규화와 같은 모양이되, 가중치가 아니라 잠재 벡터에) · λ=0 이면 기본 AE
#       · λ가 크면 z 대부분이 0에 가까워지고 복원은 덜 정확 · 입력마다 값이 큰 자리가 달라진다
#   VAE = 인코더가 잠재 벡터 하나 대신 평균과 분산(정규분포 하나)을 출력
#       · 디코더에는 그 분포에서 무작위로 뽑은 벡터를 넣는다 → 같은 이미지를 두 번 넣으면 들어가는 벡터가 달라진다
#       · 정규분포 항이 없으면 분산이 0으로 좁아져 점 하나를 쓰는 기본 AE와 같아진다
#       · 잠재 공간의 빈 곳이 줄어 두 이미지를 이은 중간 벡터도 의미 있는 이미지가 된다 (연속성 → 생성 모델)
#
# [한 줄 구분]
#   자기 지도 학습   = 데이터 자신에게서 정답을 만든다 → 사람이 붙인 라벨이 필요 없다
#   병목             = 가운데 층을 입력보다 좁게. 784→784로 두면 그냥 복사해도 손실이 0이라 특징을 골라내지 않는다
#   잠재 공간        = z를 벡터 공간으로 본 것. 비슷한 입력은 비슷한 z로 모인다 (z가 2차원이면 산점도로 시각화)
#   잠재 벡터 크기   = 32 → 16으로 줄이려면 인코더의 마지막 Linear(256,32→16)와 디코더의 첫 Linear(32→16,256)만 바꾼다
#   Seq2Seq와 차이   = 둘 다 인코더+디코더지만, Seq2Seq는 다른 시퀀스(번역)를, AE는 입력 자신을 출력한다
#   활용 ① 특징 추출 = 라벨 없는 데이터로 AE 학습 → 인코더로 잠재 벡터 → 그 벡터로 작은 분류기 학습 (디코더는 뺀다)
#   활용 ② 이상 탐지 = 정상 데이터만으로 학습 → 복원 오차가 기준값보다 크면 이상 (기준값을 낮추면 이상 판정이 늘어난다)
#   활용 ③ 생성      = 잠재 공간에서 뽑은 벡터를 디코더에 넣는다 (VAE)

try:
    import torch
    from torch import nn
except ImportError:  # PyTorch가 없는 컴퓨터에서도 파일이 끝까지 실행되도록
    torch = None

# 복습문제 MSE 손 계산: 차이 0.2, -0.2, 0, 0.4 → 제곱 0.04, 0.04, 0, 0.16 → 합 0.24 ÷ 4 = 0.06
_x4, _x4_hat = [1.0, 0.0, 0.5, 1.0], [0.8, 0.2, 0.5, 0.6]
print(f"⓪ MSE 손 계산: {sum((a - b) ** 2 for a, b in zip(_x4, _x4_hat)) / 4:.2f}  (정답 0.06)\n")


if torch is None:
    print("PyTorch가 없어서 실습은 건너뜁니다. (설치: pip install torch)\n")
    print("① 입력 images (64, 784) — 정답도 images 자신, labels 는 쓰지 않는다")
    print("② 인코더: Linear(784,256) → ReLU → Linear(256,32)  →  잠재 벡터 z (64, 32)")
    print("③ 디코더: Linear(32,256) → ReLU → Linear(256,784) → Sigmoid  →  x_hat (64, 784)")
    print("④ loss = nn.MSELoss()(x_hat, images)  →  backward → step → zero_grad")
    print("⑤ 변형: Denoising=입력에 노이즈·정답은 원본 / Sparse=loss+λΣ|z| / VAE=인코더가 평균·분산 출력")
else:
    torch.manual_seed(0)  # 결과를 실행마다 같게 고정

    # ── 1. 더미 입력: 이미지 64장을 펴 둔 (64, 784) 픽셀값 0~1 ──────────
    # 낮은 차원 패턴 8개로 만든 데이터라 32차원 병목으로도 잘 복원된다
    images = torch.sigmoid(torch.randn(64, 8) @ torch.randn(8, 784) * 0.5)
    print(f"① 입력 images {tuple(images.shape)} — 정답도 images 자신 (labels 64개는 안 쓴다)")

    # ── 2. 모델: 인코더(784→256→32) + 디코더(32→256→784) ─────────────
    class AutoEncoder(nn.Module):
        def __init__(self, latent_size=32):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(784, 256), nn.ReLU(),
                nn.Linear(256, latent_size),          # ← 병목: 잠재 벡터 크기 (여기를 16으로 줄이면 16차원)
            )
            self.decoder = nn.Sequential(
                nn.Linear(latent_size, 256), nn.ReLU(),
                nn.Linear(256, 784),
                nn.Sigmoid(),                         # 픽셀값 0~1로 맞춤
            )

        def forward(self, x):
            z = self.encoder(x)                       # 2. 압축 → 3. 잠재벡터 z
            x_hat = self.decoder(z)                   # 4. 복원
            return x_hat

    model = AutoEncoder(latent_size=32)
    z = model.encoder(images)
    x_hat = model(images)
    print(f"② 잠재 벡터 z {tuple(z.shape)} — 784개를 {z.shape[1]}개로 (784 ÷ {z.shape[1]} = {784 / z.shape[1]:.1f} → 약 {784 // z.shape[1] + 1}분의 1)")
    print(f"③ 복원 x_hat {tuple(x_hat.shape)} — Sigmoid를 지나 픽셀값 0~1 범위 (입력 {images.min().item():.2f}~{images.max().item():.2f})")
    small = AutoEncoder(latent_size=16)
    print(f"   잠재 벡터 16이면 z {tuple(small.encoder(images).shape)} — 인코더 마지막·디코더 첫 Linear만 바꾼다")

    # ── 3. 손실과 학습: 정답은 라벨(labels)이 아니라 입력 자신(images) ──
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for epoch in range(1, 101):
        x_hat = model(images)
        loss = loss_fn(x_hat, images)                 # ★ labels 가 아니라 images
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        if epoch in (1, 25, 50, 100):
            print(f"④ epoch {epoch:3d} | 복원 MSE {loss.item():.4f}")

    # ── 4. 변형 ① Denoising AE: 입력에 노이즈, 정답은 원본 x ───────────
    def salt_and_pepper(x, p=0.05):                   # p 비율 픽셀을 0(검은 점) 아니면 1(흰 점)로
        pick = torch.rand_like(x) < p
        value = (torch.rand_like(x) < 0.5).float()
        return torch.where(pick, value, x)

    denoiser = AutoEncoder(latent_size=32)
    optimizer = torch.optim.Adam(denoiser.parameters(), lr=0.001)
    for epoch in range(1, 101):
        noisy = salt_and_pepper(images)               # 미니배치마다 새 노이즈
        loss = loss_fn(denoiser(noisy), images)       # 입력 x̃(noisy) → 정답 x(원본)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        if epoch in (1, 50, 100):
            print(f"⑤ Denoising epoch {epoch:3d} | 복원 MSE {loss.item():.4f}")
    with torch.no_grad():                             # 예측: 노이즈를 더하지 않고 사진을 그대로 넣는다
        print(f"   노이즈 낀 사진 오차 {loss_fn(noisy, images).item():.4f} → Denoising 복원 후 "
              f"{loss_fn(denoiser(noisy), images).item():.4f}")

    # ── 5. 변형 ② Sparse AE: loss = 복원 MSE + λ·Σ|z| ─────────────────
    lam = 0.001
    sparse_ae = AutoEncoder(latent_size=128)          # 잠재 벡터를 크게 두고
    optimizer = torch.optim.Adam(sparse_ae.parameters(), lr=0.001)
    for epoch in range(1, 101):
        z_s = sparse_ae.encoder(images)
        sparse_loss = z_s.abs().sum(dim=1).mean()     # L_희소 = Σ|z_j| (L1, 잠재 벡터에)
        loss = loss_fn(sparse_ae.decoder(z_s), images) + lam * sparse_loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    with torch.no_grad():
        z_s = sparse_ae.encoder(images)
        print(f"⑥ Sparse AE(잠재 128) |z|<0.05 비율 {((z_s.abs() < 0.05).float().mean().item()):.0%}, "
              f"복원 MSE {loss_fn(sparse_ae.decoder(z_s), images).item():.4f}, L_희소 {z_s.abs().sum(dim=1).mean().item():.2f}")
    print(f"   λ=0 이면 항이 사라져 기본 AE와 같다 · λ가 크면 z가 0에 가까워지고 복원은 덜 정확")

    # ── 6. 변형 ③ VAE: 인코더가 잠재 벡터 대신 평균·분산(정규분포) 출력 ──
    class VAE(nn.Module):
        def __init__(self, latent_size=32):
            super().__init__()
            self.encoder = nn.Sequential(nn.Linear(784, 256), nn.ReLU())
            self.fc_mu = nn.Linear(256, latent_size)       # 평균
            self.fc_logvar = nn.Linear(256, latent_size)   # 로그 분산 (분산이 양수가 되도록)
            self.decoder = nn.Sequential(
                nn.Linear(latent_size, 256), nn.ReLU(),
                nn.Linear(256, 784), nn.Sigmoid(),
            )

        def forward(self, x):
            h = self.encoder(x)
            mu, logvar = self.fc_mu(h), self.fc_logvar(h)  # 잠재 공간의 정규분포 하나를 정한다
            std = torch.exp(0.5 * logvar)
            z = mu + torch.randn_like(std) * std           # 분포에서 무작위로 뽑은 벡터
            return self.decoder(z), mu, logvar, z

    vae = VAE()
    optimizer = torch.optim.Adam(vae.parameters(), lr=0.001)
    for epoch in range(1, 101):
        x_hat, mu, logvar, _ = vae(images)
        recon = loss_fn(x_hat, images)
        kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean()   # N(0,1)에서 멀어지지 않게 하는 항
        loss = recon + 0.001 * kl
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        if epoch in (1, 50, 100):
            print(f"⑦ VAE epoch {epoch:3d} | 복원 MSE {recon.item():.4f} | 정규분포 항 {kl.item():.2f}")
    vae.eval()
    with torch.no_grad():
        _, mu, logvar, z1 = vae(images[:1])               # 같은 이미지 두 번
        _, _, _, z2 = vae(images[:1])
    print(f"⑧ VAE: mu {tuple(mu.shape)}·logvar {tuple(logvar.shape)}는 그대로, "
          f"디코더에 들어가는 z는 매번 다름 (같은가? {torch.allclose(z1, z2)})")
    print("   잠재 공간이 빈틈없이 채워져 새 벡터도 이미지가 된다 → 두 이미지 사이 벡터는 중간 형태 (연속성)")

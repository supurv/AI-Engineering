# 12/22 텍스트 감성 분석 — 문장을 숫자로 바꿔 LSTM으로 긍정/부정 분류
# 실행: python week01/1222_sentiment_analysis.py   (PyTorch 필요: pip install torch)
#
# [핵심 명령어 — 파이프라인 한 줄]
#   문장 → 토큰화 → 어휘 사전·정수 인코딩 → 패딩 → 임베딩 → LSTM → 분류
#   1. 토큰화     text.lower().split()
#   2. 어휘 사전   {"<pad>": 0, "<unk>": 1}  + 학습 데이터에 나온 단어를 2, 3, ... 번호로
#   3. 인코딩     [vocab.get(token, 1) for token in tokens]     없는 단어는 <unk> = 1
#   4. 패딩       [0] * (max_len - len(ids)) + ids[-max_len:]   앞쪽을 0으로 채워 길이 맞춤
#   5. 모델       nn.Embedding(vocab_size, embed_dim, padding_idx=0) → nn.LSTM(embed_dim, hidden, batch_first=True) → nn.Linear(hidden, 1)
#   6. 학습       BCEWithLogitsLoss + Adam:  loss.backward() → optimizer.step() → optimizer.zero_grad()
#
# [단계별로 하는 일]
#   단계       입력 → 출력                        한 줄 설명
#   토큰화     문장 → ["the", "movie", ...]        소문자로 바꾸고 공백 기준으로 나누기
#   어휘 사전  토큰 → 번호 (0=<pad>, 1=<unk>)      빈도 많은 단어일수록 작은 번호 (학습 데이터로만 만든다)
#   패딩       길이가 다른 번호들 → (max_len,)     앞쪽을 0으로 채움 → 마지막 시점이 항상 문장의 마지막 단어
#   임베딩     (batch, len) → (batch, len, embed)  번호를 벡터로. padding_idx=0 인 <pad>는 0벡터로 고정
#   LSTM       (batch, len, embed) → h_n (1, batch, hidden)  마지막 Hidden State = 문장 전체의 요약
#   분류       h_n[-1] (batch, hidden) → 점수 (batch, 1)     sigmoid를 취하면 긍정일 확률
#
# [한 줄 구분]
#   <pad> = 0, <unk> = 1   = 빈자리 채우는 토큰 / 사전에 없는 단어
#   padding_idx=0          = <pad>의 임베딩을 0으로 두고 학습하지 않는다
#   Many-to-One            = 문장을 끝까지 읽고 마지막 h 하나로 분류 (감성 분석)
#   BCEWithLogitsLoss      = 이진 분류 (출력 1개 + sigmoid). 확인문제는 긍정·부정 점수 2개 + CrossEntropyLoss
#   앞쪽 패딩               = 0을 뒤에 두면 LSTM이 문장을 다 읽고도 <pad>를 더 처리하게 된다

try:
    import torch
    from torch import nn
except ImportError:  # PyTorch가 없는 컴퓨터에서도 파일이 끝까지 실행되도록
    torch = None


if torch is None:
    print("PyTorch가 없어서 실습은 건너뜁니다. (설치: pip install torch)\n")
    print("① 문장 → 토큰화 → 어휘 사전(0=<pad>, 1=<unk>) → 패딩(앞쪽 0) → 임베딩 → LSTM → 분류")
    print("② 패딩: [0] * (max_len - len(ids)) + ids[-max_len:]  → 마지막 시점이 문장의 끝 단어")
    print("③ 모델: Embedding(vocab_size, embed_dim, padding_idx=0) → LSTM(batch_first=True) → Linear(hidden, 1)")
    print("④ 마지막 Hidden State h_n[-1]로 분류, BCEWithLogitsLoss로 긍정/부정 이진 분류")
else:
    torch.manual_seed(0)  # 결과를 실행마다 같게 고정

    # ── 1. 더미 영화 리뷰 (긍정 1, 부정 0) ─────────────────────────
    reviews = [
        ("the movie was great", 1),
        ("loved it", 1),
        ("the acting was wonderful", 1),
        ("the music was beautiful", 1),
        ("the movie was boring", 0),
        ("i hated the ending", 0),
        ("the acting was terrible", 0),
        ("the music was awful", 0),
    ]
    texts = [text for text, _ in reviews]
    labels = [label for _, label in reviews]

    # ── 2. 토큰화 + 어휘 사전 + 인코딩 ──────────────────────────────
    def tokenize(text):
        return text.lower().split()

    vocab = {"<pad>": 0, "<unk>": 1}
    for tokens in (tokenize(text) for text in texts):
        for token in tokens:
            if token not in vocab:
                vocab[token] = len(vocab)
    print(f"① 어휘 사전 {len(vocab)}개: {vocab}")

    def encode(tokens):
        return [vocab.get(token, vocab["<unk>"]) for token in tokens]

    # ── 3. 패딩: 긴 문장은 뒤쪽만 남기고, 짧은 문장은 앞쪽을 0으로 채움 ──
    max_len = max(len(tokenize(text)) for text in texts)

    def pad(indices):
        indices = indices[-max_len:]
        return [0] * (max_len - len(indices)) + indices

    x = torch.tensor([pad(encode(tokenize(text))) for text in texts])   # (8, 4) 번호
    y = torch.tensor(labels, dtype=torch.float32)                      # (8,) 0 또는 1
    print(f"② 입력 {tuple(x.shape)}, 첫 문장: {pad(encode(tokenize(texts[0])))}")
    print(f"   짧은 문장 '{texts[1]}' → {pad(encode(tokenize(texts[1])))} (앞쪽을 0으로)")

    # ── 4. 모델: Embedding → LSTM → Linear ─────────────────────────
    class SentimentLSTM(nn.Module):
        def __init__(self, vocab_size, embed_dim, hidden_size):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)  # 번호 → 벡터, <pad>는 0 고정
            self.lstm = nn.LSTM(embed_dim, hidden_size, batch_first=True)        # (batch, 길이, embed) → h_n
            self.fc = nn.Linear(hidden_size, 1)                                  # Hidden State → 긍정 점수 1개

        def forward(self, x):
            embedded = self.embedding(x)                                         # (batch, 길이) → (batch, 길이, embed)
            _, (h_n, _) = self.lstm(embedded)                                    # h_n: (1, batch, hidden)
            return self.fc(h_n[-1]).squeeze(1)                                   # 마지막 시점 h로 분류 → (batch,)

    model = SentimentLSTM(len(vocab), embed_dim=8, hidden_size=16)
    print(f"③ 모델 출력 {tuple(model(x).shape)}, 파라미터 {sum(p.numel() for p in model.parameters()):,}개\n")

    # ── 5. 학습: BCEWithLogitsLoss (출력 점수 → sigmoid → 이진 확률) ──
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for epoch in range(1, 51):
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        if epoch in (1, 10, 25, 50):
            accuracy = ((torch.sigmoid(logits) > 0.5).float() == y).float().mean().item()
            print(f"④ epoch {epoch:2d} | loss {loss.item():.4f} | 정확도 {accuracy * 100:.0f}%")

    # ── 6. 새 문장 예측: 같은 전처리(토큰화→인코딩→패딩) 후 sigmoid ────
    def predict(text):
        model.eval()
        with torch.no_grad():
            return torch.sigmoid(model(torch.tensor([pad(encode(tokenize(text)))]))).item()

    print()
    for text in ["the story was wonderful", "the acting was terrible", "the ending was great", "the movie was awful"]:
        print(f"⑤ 긍정일 확률 {predict(text):.2f} | {text}")

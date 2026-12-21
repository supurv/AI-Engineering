# 12/21 RNN 기초 — 한 시점씩 읽는 신경망 (RNN → LSTM → GRU)
# 실행: python week01/1221_rnn_basics.py   (PyTorch 필요: pip install torch)
#
# [핵심 명령어 — 세 줄이면 RNN·LSTM·GRU가 돈다]
#   1. 한 시점 계산   h_t = tanh(W_x x_t + W_h h_{t-1} + b)          h_0 = 0 벡터
#   2. 모델 만들기    nn.RNN(input_size, hidden_size, batch_first=True)   → out, h_n
#   3. 셀 바꾸기      nn.LSTM(...) → out, (h_n, c_n)   /   nn.GRU(...) → out, h_n
#   입력 모양: (batch, seq_len, input_size) — 시퀀스 길이가 달라도 같은 모델·같은 가중치
#
# [RNN → LSTM → GRU 한눈에 보기]
#   모델   상태              게이트                    시점당 계산          기울기 전달
#   RNN    h 하나            없음                      tanh(Wx·x + Wh·h)    매 시점 곱해져 소실/폭발
#   LSTM   h + C (장기 기억) Forget·Input·Output (3)   C = f⊙C + i⊙C̃       C는 덧셈 통로 → 오래 흐름
#   GRU    h 하나            Update·Reset (2)          C 없이 h로 섞음      파라미터는 LSTM의 3/4
#
# [한 줄 구분]
#   Hidden State (h) = 지금까지 읽은 내용의 요약. 다음 시점으로 전달 (Tanh → -1~1)
#   Cell State (C)   = LSTM만의 장기 기억. Forget(버리기)·Input(추가)·Output(내보내기) 게이트로 갱신
#   게이트           = Sigmoid(0~1)로 "얼마나 통과시킬지" 결정. 1에 가까우면 그대로 통과
#   입출력 형태      = One-to-One / One-to-Many(캡셔닝) / Many-to-One(감성 분석) / Many-to-Many(번역)
#   장기 의존성 문제 = 긴 시퀀스에서 앞쪽 정보가 마지막까지 닿지 못하는 문제 (0.9^100 ≈ 0.000027)
#   양방향 RNN       = 앞→뒤, 뒤→앞 두 방향의 h를 이어 붙인다 (특성 2배)
#   Seq2Seq          = 인코더(마지막 h = 문맥 벡터) + 디코더 → 길이가 다른 시퀀스를 변환, 긴 문장은 어텐션
#   Self-Attention   = 모든 위치가 모든 위치를 한 번에 참고 → 장기 의존성↓·병렬 처리↑ (트랜스포머)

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
    print("① RNN 한 시점: h_t = tanh(W_x x_t + W_h h_{t-1} + b),  h_0 = 0 벡터")
    print("② 입력 (batch, seq_len, input_size) → out = 모든 시점의 h, h_n = 마지막 h")
    print("③ 파라미터: RNN 416개 / LSTM 1,664개 / GRU 1,248개 (GRU = LSTM의 3/4)")
    print("④ 양방향 LSTM: 출력 특성 16 → 32 (앞 방향 16 + 뒤 방향 16)")
    print(f"⑤ 기울기 소실: 0.9를 100번 곱하면 {0.9 ** 100:.6f}")
else:
    torch.manual_seed(0)  # 결과를 실행마다 같게 고정

    # ── 1. RNN 한 시점 수식 그대로 계산해 보기 ──────────────────────
    # "고양이가 쥐를 잡았다" = 3시점, 단어 벡터 2차원, Hidden State 3차원
    words = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])   # (3시점, 2차원)
    rnn = nn.RNN(input_size=2, hidden_size=3, batch_first=True)
    out, h_n = rnn(words.unsqueeze(0))        # (1, 3, 2) → out (1, 3, 3), h_n (1, 1, 3)
    print(f"① nn.RNN: 입력 {tuple(words.unsqueeze(0).shape)} → out {tuple(out.shape)}, "
          f"h_n {tuple(h_n.shape)}")

    h = torch.zeros(3)                        # h_0 = 0 벡터
    for t in range(3):                        # 시점마다 같은 W_x, W_h를 다시 쓴다
        h = torch.tanh(words[t] @ rnn.weight_ih_l0.T + rnn.bias_ih_l0
                       + h @ rnn.weight_hh_l0.T + rnn.bias_hh_l0)
    print(f"   손으로 계산한 h_3 == nn.RNN의 h_n: {torch.allclose(h, h_n[0, 0])}")
    print(f"   out의 마지막 시점 == h_n: {torch.allclose(out[0, -1], h_n[0, 0])}\n")

    # ── 2. nn.RNN · nn.LSTM · nn.GRU 비교: 모양과 파라미터 ──────────
    x = torch.randn(2, 10, 8)                 # (배치 2, 시점 10, 특성 8) — 길이는 자유
    for name, cell in [("RNN ", nn.RNN), ("LSTM", nn.LSTM), ("GRU ", nn.GRU)]:
        net = cell(input_size=8, hidden_size=16, batch_first=True)
        out, hidden = net(x)
        if isinstance(hidden, tuple):         # LSTM만 (h_n, c_n) 두 개
            state = f"(h_n, c_n) {tuple(hidden[0].shape)}"
        else:
            state = f"h_n {tuple(hidden.shape)}"
        print(f"② {name}: out {tuple(out.shape)}, {state}, 파라미터 {count_params(net):,}개")
    lstm_p = count_params(nn.LSTM(8, 16, batch_first=True))
    gru_p = count_params(nn.GRU(8, 16, batch_first=True))
    print(f"   GRU는 LSTM의 {gru_p / lstm_p:.0%} (게이트 4개 → 3개, Cell State 대신 h 하나)\n")

    # ── 3. LSTM의 게이트 4묶음: i(Input)·f(Forget)·g(Candidate)·o(Output) ──
    lstm = nn.LSTM(input_size=8, hidden_size=16, batch_first=True)
    out, (h_n, c_n) = lstm(x)
    gates = x @ lstm.weight_ih_l0.T + lstm.bias_ih_l0    # (2, 10, 64) = 4 × 16
    print(f"③ LSTM: h_n {tuple(h_n.shape)} (이번 시점 출력) + c_n {tuple(c_n.shape)} (오래 가는 기억)")
    print(f"   게이트 한 번 계산: {tuple(gates.shape)} = 4묶음(i·f·g·o) × 16")
    print("   f(Forget)가 1에 가까우면 C가 그대로 전달 → 기울기도 먼 시점까지 흐른다\n")

    # ── 4. Many-to-One 분류: 마지막 시점의 h만 분류기에 넣는다 ──────
    classifier = nn.Linear(16, 2)             # 긍정 / 부정 2개
    logits = classifier(out[:, -1, :])        # out[:, -1, :] == h_n
    print(f"④ Many-to-One 분류: out[:, -1] {tuple(out[:, -1].shape)} → logits {tuple(logits.shape)}")

    # ── 5. 양방향 LSTM: 앞→뒤 + 뒤→앞 두 방향을 이어 붙인다 ──────────
    bilstm = nn.LSTM(input_size=8, hidden_size=16, batch_first=True, bidirectional=True)
    bi_out, _ = bilstm(x)
    print(f"⑤ 양방향 LSTM(BiLSTM): out {tuple(bi_out.shape)} — 특성 32 = 16×2 (두 방향)")

    # ── 6. 장기 의존성: 20시점 중 첫 입력만 바꾼 두 시퀀스 ──────────
    a = torch.randn(1, 20, 4)
    b = a.clone()
    b[0, 0] = -a[0, 0]                        # 첫 시점 입력만 반대로
    rnn20 = nn.RNN(4, 8, batch_first=True)
    with torch.no_grad():
        oa, ob = rnn20(a)[0][0], rnn20(b)[0][0]
    gap = (oa - ob).abs().mean(dim=1)         # 시점마다 두 Hidden State의 차이
    print(f"\n⑥ 첫 입력의 차이: 시점 1 {gap[0]:.4f} → 시점 20 {gap[-1]:.6f}")
    print("   거의 사라진다 → 기본 RNN의 장기 의존성 문제 (LSTM·GRU·어텐션으로 해결)")

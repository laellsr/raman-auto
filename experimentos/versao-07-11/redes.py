"""Redes profundas para espectros Raman (PyTorch, GPU quando disponível).

Arquiteturas:
- DeepCNN  — Liu et al. (2017), estilo LeNet-5: 3 convoluções 1D (núcleos 21, 11, 5) + pooling,
             camada densa e classificador (descrição do benchmark de Sineesh & Kamsali, 2026).
- SANet    — Deng et al. (2021): 5 blocos multiescala, cada um com 6 convoluções paralelas
             (núcleos 3 a 13), atenção por canal (squeeze-and-excitation) e convolução pontual.
- RamanNet — Ibtehaz et al. (2023): janelas deslizantes sobrepostas, cada uma com SEUS PRÓPRIOS
             pesos (sem compartilhamento), concatenação, MLP, embedding e classificador; perda =
             entropia cruzada + triplet loss no embedding.
- RSMLP    — [DESATIVADO, código comentado] adaptação de RS-MLP (Analyst 150:1823, 2025) para classificação: extrator com
             convoluções dilatadas (32→64→128, núcleos 7→5→3) + blocos residuais pré-ativação,
             reduzindo o espectro a 64 segmentos; duas atenções multi-cabeça paralelas (8 cabeças);
             MLP-Mixer (mistura entre segmentos e entre canais); cabeça de classificação.
             Removidos: codificação de substâncias puras, saídas de concentração e aumento por GAN.

Treino (igual para todas as redes):
- padronização por número de onda com média/desvio do TREINO (parte do modelo);
- entropia cruzada com pesos balanceados por classe (mesmo peso total para cada classe);
- Adam (weight_decay 1e-4), até MAX_EPOCAS, parada antecipada pela acurácia balanceada numa
  validação separada POR LOTE dentro do treino; o checkpoint da melhor época é o modelo final;
- taxa de aprendizado escolhida nessa mesma validação (grade pequena, fixada a priori).
"""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupShuffleSplit, LeaveOneGroupOut

SEMENTE = 0
MAX_EPOCAS = 60
PACIENCIA = 10
LOTE_TREINO = 32
GRADE_LR = [1e-3, 1e-4]


# ------------------------------------------------------------------------ dispositivo
FRACAO_MEMORIA_GPU = 0.9   # teto de memória da GPU que este processo pode alocar


def configurar_dispositivo(verbose=True, fracao_memoria=FRACAO_MEMORIA_GPU):
    """GPU (CUDA) primeiro; CPU se não houver. Limita o processo a `fracao_memoria` da memória da GPU."""
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        torch.cuda.set_per_process_memory_fraction(fracao_memoria, 0)
        if verbose:
            total = torch.cuda.get_device_properties(0).total_memory / 2**30
            print(f"Usando GPU: {torch.cuda.get_device_name(0)} (CUDA {torch.version.cuda}, PyTorch {torch.__version__})")
            print(f"Teto de memória: {fracao_memoria:.0%} de {total:.1f} GB = {fracao_memoria * total:.1f} GB")
    else:
        dev = torch.device("cpu")
        if verbose:
            print(f"GPU não disponível — usando CPU (PyTorch {torch.__version__})")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return dev


DISPOSITIVO = configurar_dispositivo(verbose=False)


def fixar_semente(s=SEMENTE):
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


# -------------------------------------------------------------------------- modelos
class DeepCNN(nn.Module):
    def __init__(self, n_pontos, n_classes):
        super().__init__()
        def bloco(ci, co, k):
            return nn.Sequential(nn.Conv1d(ci, co, k, padding=k // 2), nn.BatchNorm1d(co),
                                 nn.LeakyReLU(), nn.MaxPool1d(2))
        self.features = nn.Sequential(bloco(1, 16, 21), bloco(16, 32, 11), bloco(32, 64, 5))
        with torch.no_grad():
            n_flat = self.features(torch.zeros(1, 1, n_pontos)).numel()
        self.classificador = nn.Sequential(nn.Flatten(), nn.Linear(n_flat, 2048), nn.LeakyReLU(),
                                           nn.Dropout(0.5), nn.Linear(2048, n_classes))

    def forward(self, x):
        return self.classificador(self.features(x))


class _SE(nn.Module):
    def __init__(self, c, r=8):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(c, max(c // r, 4)), nn.ReLU(), nn.Linear(max(c // r, 4), c), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x.mean(-1)).unsqueeze(-1)


class _BlocoMultiescala(nn.Module):
    def __init__(self, ci, co, nucleos=(3, 5, 7, 9, 11, 13), ramo=16):
        super().__init__()
        self.ramos = nn.ModuleList([nn.Sequential(nn.Conv1d(ci, ramo, k, padding=k // 2),
                                                  nn.BatchNorm1d(ramo), nn.ReLU()) for k in nucleos])
        self.atencao = _SE(ramo * len(nucleos))
        self.pontual = nn.Sequential(nn.Conv1d(ramo * len(nucleos), co, 1), nn.BatchNorm1d(co), nn.ReLU())

    def forward(self, x):
        return self.pontual(self.atencao(torch.cat([r(x) for r in self.ramos], 1)))


class SANet(nn.Module):
    def __init__(self, n_pontos, n_classes):
        super().__init__()
        canais = [1, 32, 64, 64, 32, 32]
        blocos = []
        for i in range(5):
            blocos += [_BlocoMultiescala(canais[i], canais[i + 1]), nn.MaxPool1d(2)]
        self.backbone = nn.Sequential(*blocos)
        with torch.no_grad():
            n_flat = self.backbone(torch.zeros(1, 1, n_pontos)).numel()
        self.cabeca = nn.Sequential(nn.Flatten(), nn.Dropout(0.4), nn.Linear(n_flat, 128), nn.ReLU(),
                                    nn.Dropout(0.4), nn.Linear(128, n_classes))

    def forward(self, x):
        return self.cabeca(self.backbone(x))


class RamanNet(nn.Module):
    """Pesos independentes por janela, implementados com einsum: (lote, janelas, w) × (janelas, w, h)."""

    def __init__(self, n_pontos, n_classes, janela=50, passo=25, h_janela=25, emb=256):
        super().__init__()
        self.janela, self.passo = janela, passo
        self.nj = (n_pontos - janela) // passo + 1
        self.W = nn.Parameter(torch.randn(self.nj, janela, h_janela) * (2 / janela) ** 0.5)
        self.b = nn.Parameter(torch.zeros(self.nj, h_janela))
        self.bn_j = nn.BatchNorm1d(self.nj * h_janela)
        self.mlp = nn.Sequential(nn.Dropout(0.4), nn.Linear(self.nj * h_janela, 512), nn.BatchNorm1d(512),
                                 nn.LeakyReLU(), nn.Dropout(0.25), nn.Linear(512, emb), nn.BatchNorm1d(emb),
                                 nn.LeakyReLU())
        self.cabeca = nn.Linear(emb, n_classes)
        self.usa_triplet = True

    def embedding(self, x):
        x = x.squeeze(1)
        jan = torch.stack([x[:, i * self.passo: i * self.passo + self.janela] for i in range(self.nj)], 1)
        h = torch.einsum("bjw,jwh->bjh", jan, self.W) + self.b
        h = F.leaky_relu(self.bn_j(h.flatten(1)))
        return self.mlp(h)

    def forward(self, x, com_embedding=False):
        e = self.embedding(x)
        return (self.cabeca(e), e) if com_embedding else self.cabeca(e)


# ===================== RS-MLP — DESATIVADO (comentado em 2026-11-07) =====================
# Motivo: lento demais para o protocolo aninhado. Na RTX 3060 levou ~400 s por execução
# (10 rodadas × 2 taxas de aprendizado), contra 20–120 s das outras redes; o resultado parcial
# (3 classes, pré-processado) foi acurácia balanceada 0,287, no nível do acaso.
# Para reativar: descomente o bloco abaixo e a entrada "RS-MLP" em ARQUITETURAS.
# ==========================================================================================
# class _ConvBlock(nn.Module):
#     def __init__(self, ci, co, k, dilatacao):
#         super().__init__()
#         self.net = nn.Sequential(nn.Conv1d(ci, co, k, padding=dilatacao * (k // 2), dilation=dilatacao),
#                                  nn.BatchNorm1d(co), nn.GELU(),
#                                  nn.Conv1d(co, co, 3, stride=2, padding=1), nn.BatchNorm1d(co), nn.GELU())
#
#     def forward(self, x):
#         return self.net(x)
#
#
# class _ResBlockPreAtivacao(nn.Module):
#     def __init__(self, c):
#         super().__init__()
#         self.n1, self.c1 = nn.LayerNorm(c), nn.Conv1d(c, c, 3, padding=1)
#         self.n2, self.c2 = nn.LayerNorm(c), nn.Conv1d(c, c, 3, padding=1)
#
#     def forward(self, x):                       # x: (B, C, L)
#         h = self.c1(F.gelu(self.n1(x.transpose(1, 2)).transpose(1, 2)))
#         h = self.c2(F.gelu(self.n2(h.transpose(1, 2)).transpose(1, 2)))
#         return x + h
#
#
# class _Mixer(nn.Module):
#     def __init__(self, n_tokens, c, exp=2):
#         super().__init__()
#         self.n1, self.n2 = nn.LayerNorm(c), nn.LayerNorm(c)
#         self.tokens = nn.Sequential(nn.Linear(n_tokens, n_tokens * exp), nn.GELU(), nn.Linear(n_tokens * exp, n_tokens))
#         self.canais = nn.Sequential(nn.Linear(c, c * exp), nn.GELU(), nn.Linear(c * exp, c))
#
#     def forward(self, x):                       # x: (B, L, C)
#         x = x + self.tokens(self.n1(x).transpose(1, 2)).transpose(1, 2)
#         return x + self.canais(self.n2(x))
#
#
# class RSMLP(nn.Module):
#     N_ENTRADA = 512      # o artigo trabalha com vetores de 512 pontos -> 64 segmentos
#
#     def __init__(self, n_pontos, n_classes, dropout=0.3):
#         super().__init__()
#         self.extrator = nn.Sequential(
#             _ConvBlock(1, 32, 7, 1), _ResBlockPreAtivacao(32),
#             _ConvBlock(32, 64, 5, 2), _ResBlockPreAtivacao(64),
#             _ConvBlock(64, 128, 3, 4), _ResBlockPreAtivacao(128))
#         self.att_posicao = nn.MultiheadAttention(128, 8, batch_first=True, dropout=0.1)
#         self.att_intensidade = nn.MultiheadAttention(128, 8, batch_first=True, dropout=0.1)
#         self.fusao = nn.Linear(256, 128)
#         self.mixer = nn.Sequential(_Mixer(64, 128), _Mixer(64, 128))
#         self.cabeca = nn.Sequential(nn.LayerNorm(128), nn.Dropout(dropout), nn.Linear(128, 64), nn.GELU(),
#                                     nn.Dropout(dropout), nn.Linear(64, n_classes))
#
#     def forward(self, x):
#         x = F.interpolate(x, size=self.N_ENTRADA, mode="linear", align_corners=True)
#         h = self.extrator(x).transpose(1, 2)    # (B, 64, 128)
#         hp, _ = self.att_posicao(h, h, h)
#         hi, _ = self.att_intensidade(h, h, h)
#         h = h + self.fusao(torch.cat([hp, hi], -1))
#         h = self.mixer(h)
#         return self.cabeca(h.mean(1))
#
#
ARQUITETURAS = {"Deep CNN": DeepCNN, "SANet": SANet, "RamanNet": RamanNet}
# ARQUITETURAS["RS-MLP"] = RSMLP   # desativado (ver bloco comentado acima)


# --------------------------------------------------------------------------- treino
def _triplet_batch_hard(emb, y, margem=0.5):
    e = F.normalize(emb, dim=1)
    d = torch.cdist(e, e)
    mesmo = y[:, None] == y[None, :]
    pos = (d * mesmo.float()).max(1).values
    neg = (d + mesmo.float() * 1e6).min(1).values
    validos = (mesmo.sum(1) > 1) & ((~mesmo).sum(1) > 0)
    if validos.sum() == 0:
        return emb.sum() * 0
    return F.relu(pos - neg + margem)[validos].mean()


def _tensor(X):
    return torch.as_tensor(X, dtype=torch.float32, device=DISPOSITIVO).unsqueeze(1)


@torch.no_grad()
def _prever(modelo, X, lote=256):
    modelo.eval()
    saidas = [modelo(_tensor(X[i:i + lote])).argmax(1).cpu().numpy() for i in range(0, len(X), lote)]
    return np.concatenate(saidas)


def treinar(arquitetura, Xtr, ytr_idx, Xva, yva_idx, n_classes, lr, semente=SEMENTE, lambda_triplet=0.5):
    """Treina com parada antecipada pela acurácia balanceada na validação. Retorna (modelo, melhor_bacc, época)."""
    fixar_semente(semente)
    modelo = arquitetura(Xtr.shape[1], n_classes).to(DISPOSITIVO)
    contagem = np.bincount(ytr_idx, minlength=n_classes)
    pesos = torch.as_tensor(len(ytr_idx) / (n_classes * np.maximum(contagem, 1)), dtype=torch.float32, device=DISPOSITIVO)
    ce = nn.CrossEntropyLoss(weight=pesos)
    opt = torch.optim.Adam(modelo.parameters(), lr=lr, weight_decay=1e-4)
    Xt, yt = _tensor(Xtr), torch.as_tensor(ytr_idx, device=DISPOSITIVO)
    g = torch.Generator(device="cpu").manual_seed(semente)
    melhor, melhor_estado, melhor_ep, sem_melhora = -1.0, None, 0, 0
    for ep in range(1, MAX_EPOCAS + 1):
        modelo.train()
        ordem = torch.randperm(len(yt), generator=g)
        for i in range(0, len(ordem), LOTE_TREINO):
            idx = ordem[i:i + LOTE_TREINO]
            if len(idx) < 2:
                continue
            opt.zero_grad()
            if getattr(modelo, "usa_triplet", False):
                logits, emb = modelo(Xt[idx], com_embedding=True)
                perda = ce(logits, yt[idx]) + lambda_triplet * _triplet_batch_hard(emb, yt[idx])
            else:
                perda = ce(modelo(Xt[idx]), yt[idx])
            perda.backward()
            opt.step()
        bacc = balanced_accuracy_score(yva_idx, _prever(modelo, Xva))
        if bacc > melhor:
            melhor, melhor_ep, sem_melhora = bacc, ep, 0
            melhor_estado = {k: v.detach().clone() for k, v in modelo.state_dict().items()}
        else:
            sem_melhora += 1
            if sem_melhora >= PACIENCIA:
                break
    modelo.load_state_dict(melhor_estado)
    return modelo, melhor, melhor_ep


def _divisao_validacao(y, lotes, classes, tamanho=0.25, tentativas=200):
    """Separa lotes inteiros para validação, garantindo todas as classes nos dois lados.
    Se for impossível (bases pequenas, com sessões de 1–2 espectros), recorre a uma divisão
    estratificada por espectro DENTRO do treino — o teste continua sendo um lote inteiro de fora.
    Retorna (treino, validação, tipo)."""
    for s in range(tentativas):
        tr, va = next(GroupShuffleSplit(1, test_size=tamanho, random_state=SEMENTE + s).split(y, y, lotes))
        if set(y[tr]) >= set(classes) and set(y[va]) >= set(classes):
            return tr, va, "por lote"
    from sklearn.model_selection import StratifiedShuffleSplit
    tr, va = next(StratifiedShuffleSplit(1, test_size=tamanho, random_state=SEMENTE).split(y, y))
    return tr, va, "por espectro (fallback)"


def avaliar_lolo_rede(arquitetura, X, y, lotes, classes, verbose=False):
    """Validação externa deixando um lote de fora. Dentro do treino: validação por lote para escolher a
    taxa de aprendizado e a época (parada antecipada). Padronização com estatísticas do treino interno.
    Retorna (predições, registros por fold)."""
    y = np.asarray(y)
    mapa = {c: i for i, c in enumerate(classes)}
    yi = np.array([mapa[c] for c in y])
    pred = np.empty_like(y)
    registros = []
    for k, (tr, te) in enumerate(LeaveOneGroupOut().split(X, y, lotes)):
        t0 = time.time()
        itr, iva, tipo_val = _divisao_validacao(y[tr], lotes[tr], classes)
        tr_in, va_in = tr[itr], tr[iva]
        mu, dp = X[tr_in].mean(0), X[tr_in].std(0) + 1e-8
        Z = (X - mu) / dp
        melhor = (-1, None, None, None)
        for lr in GRADE_LR:
            m, b, ep = treinar(arquitetura, Z[tr_in], yi[tr_in], Z[va_in], yi[va_in], len(classes), lr)
            if b > melhor[0]:
                melhor = (b, m, lr, ep)
        b, m, lr, ep = melhor
        pred[te] = np.array(classes)[_prever(m, Z[te])]
        registros.append({"lote_teste": lotes[te][0], "lr": lr, "epoca": ep, "bacc_validacao": b, "validacao": tipo_val,
                          "tempo_s": time.time() - t0})
        if verbose:
            print(f"   fold {k + 1:2d} ({lotes[te][0]:15s}) lr={lr:g} época={ep:2d} bacc_val={b:.3f} ({time.time() - t0:.0f} s)")
        del m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return pred, registros

"""Redes profundas para espectros Raman (PyTorch; GPU quando disponível). Módulo opcional.

- Deep CNN — Liu et al. (2017): 3 convoluções 1D (núcleos 21, 11, 5) + pooling, densa e classificador.
- SANet    — Deng et al. (2021): 5 blocos multiescala (6 convoluções paralelas, núcleos 3–13) com atenção por canal.
- RamanNet — Ibtehaz et al. (2023): janelas deslizantes com pesos próprios, embedding e perda com triplet loss.

Treino igual para todas: padronização com média/desvio do treino interno; entropia cruzada com pesos
balanceados; Adam; parada antecipada pela acurácia balanceada numa validação separada POR GRUPO dentro
do treino; taxa de aprendizado escolhida nessa mesma validação. As dimensões se adaptam ao nº de canais.
Opcional (`modelos.redes_retreino_final`): retreino final com todos os doadores de treino ou ensemble.
"""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit

MAX_EPOCAS, PACIENCIA, LOTE_TREINO, GRADE_LR = 60, 10, 32, [1e-3, 1e-4]
DISPOSITIVO = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True


def descricao_dispositivo():
    if DISPOSITIVO.type == "cuda":
        return f"GPU {torch.cuda.get_device_name(0)} (PyTorch {torch.__version__})"
    return f"CPU (PyTorch {torch.__version__})"


def _semente(s):
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


class DeepCNN(nn.Module):
    def __init__(self, n_pontos, n_classes):
        super().__init__()
        def bloco(ci, co, k):
            return nn.Sequential(nn.Conv1d(ci, co, k, padding=k // 2), nn.BatchNorm1d(co), nn.LeakyReLU(), nn.MaxPool1d(2))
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
    def __init__(self, n_pontos, n_classes, janela=50, passo=25, h_janela=25, emb=256):
        super().__init__()
        janela = min(janela, n_pontos)
        self.janela, self.passo = janela, passo
        self.nj = (n_pontos - janela) // passo + 1
        self.W = nn.Parameter(torch.randn(self.nj, janela, h_janela) * (2 / janela) ** 0.5)
        self.b = nn.Parameter(torch.zeros(self.nj, h_janela))
        self.bn_j = nn.BatchNorm1d(self.nj * h_janela)
        self.mlp = nn.Sequential(nn.Dropout(0.4), nn.Linear(self.nj * h_janela, 512), nn.BatchNorm1d(512),
                                 nn.LeakyReLU(), nn.Dropout(0.25), nn.Linear(512, emb), nn.BatchNorm1d(emb), nn.LeakyReLU())
        self.cabeca = nn.Linear(emb, n_classes)
        self.usa_triplet = True

    def forward(self, x, com_embedding=False):
        x = x.squeeze(1)
        jan = torch.stack([x[:, i * self.passo: i * self.passo + self.janela] for i in range(self.nj)], 1)
        h = torch.einsum("bjw,jwh->bjh", jan, self.W) + self.b
        e = self.mlp(F.leaky_relu(self.bn_j(h.flatten(1))))
        return (self.cabeca(e), e) if com_embedding else self.cabeca(e)


ARQUITETURAS = {"Deep CNN": DeepCNN, "SANet": SANet, "RamanNet": RamanNet}


def _triplet(emb, y, margem=0.5):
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
    return np.concatenate([modelo(_tensor(X[i:i + lote])).argmax(1).cpu().numpy() for i in range(0, len(X), lote)])


def _treinar(arq, Xtr, ytr, Xva, yva, n_classes, lr, semente):
    _semente(semente)
    modelo = arq(Xtr.shape[1], n_classes).to(DISPOSITIVO)
    cont = np.bincount(ytr, minlength=n_classes)
    pesos = torch.as_tensor(len(ytr) / (n_classes * np.maximum(cont, 1)), dtype=torch.float32, device=DISPOSITIVO)
    ce = nn.CrossEntropyLoss(weight=pesos)
    opt = torch.optim.Adam(modelo.parameters(), lr=lr, weight_decay=1e-4)
    Xt, yt = _tensor(Xtr), torch.as_tensor(ytr, device=DISPOSITIVO)
    g = torch.Generator(device="cpu").manual_seed(semente)
    melhor, estado, melhor_ep, sem_melhora = -1.0, None, 0, 0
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
                perda = ce(logits, yt[idx]) + 0.5 * _triplet(emb, yt[idx])
            else:
                perda = ce(modelo(Xt[idx]), yt[idx])
            perda.backward()
            opt.step()
        bacc = balanced_accuracy_score(yva, _prever(modelo, Xva))
        if bacc > melhor:
            melhor, melhor_ep, sem_melhora = bacc, ep, 0
            estado = {k: v.detach().clone() for k, v in modelo.state_dict().items()}
        else:
            sem_melhora += 1
            if sem_melhora >= PACIENCIA:
                break
    modelo.load_state_dict(estado)
    return modelo, melhor, melhor_ep


def _validacao_interna(y, grupos, n_classes, semente, tamanho=0.25):
    """Separa grupos inteiros para validação, com todas as classes nos dois lados; se for impossível
    (ou se não houver grupos), usa divisão estratificada por espectro dentro do treino."""
    if grupos is not None and len(np.unique(grupos)) >= 2:
        for s in range(200):
            tr, va = next(GroupShuffleSplit(1, test_size=tamanho, random_state=semente + s).split(y, y, grupos))
            if len(np.unique(y[tr])) == n_classes and len(np.unique(y[va])) == n_classes:
                return tr, va, "por grupo"
    tr, va = next(StratifiedShuffleSplit(1, test_size=tamanho, random_state=semente).split(y, y))
    return tr, va, "por espectro"


def _treinar_fixo(arq, Xtr, ytr, n_classes, lr, epocas, semente):
    """Como `_treinar`, mas sem validação: treina exatamente `epocas` épocas (retreino final)."""
    _semente(semente)
    modelo = arq(Xtr.shape[1], n_classes).to(DISPOSITIVO)
    cont = np.bincount(ytr, minlength=n_classes)
    pesos = torch.as_tensor(len(ytr) / (n_classes * np.maximum(cont, 1)), dtype=torch.float32, device=DISPOSITIVO)
    ce = nn.CrossEntropyLoss(weight=pesos)
    opt = torch.optim.Adam(modelo.parameters(), lr=lr, weight_decay=1e-4)
    Xt, yt = _tensor(Xtr), torch.as_tensor(ytr, device=DISPOSITIVO)
    g = torch.Generator(device="cpu").manual_seed(semente)
    for _ in range(epocas):
        modelo.train()
        ordem = torch.randperm(len(yt), generator=g)
        for i in range(0, len(ordem), LOTE_TREINO):
            idx = ordem[i:i + LOTE_TREINO]
            if len(idx) < 2:
                continue
            opt.zero_grad()
            if getattr(modelo, "usa_triplet", False):
                logits, emb = modelo(Xt[idx], com_embedding=True)
                perda = ce(logits, yt[idx]) + 0.5 * _triplet(emb, yt[idx])
            else:
                perda = ce(modelo(Xt[idx]), yt[idx])
            perda.backward()
            opt.step()
    return modelo.eval()


@torch.no_grad()
def _probs(modelo, Z, lote=256):
    modelo.eval()
    return np.concatenate([torch.softmax(modelo(_tensor(Z[i:i + lote])), 1).cpu().numpy() for i in range(0, len(Z), lote)])


def _validacoes_distintas(y, grupos, n_classes, n=3):
    """Até `n` divisões internas com conjuntos de validação diferentes (doadores em rodízio) e todas as
    classes dos dois lados; sem grupos, divisões estratificadas por espectro com sementes diferentes."""
    if grupos is None or len(np.unique(grupos)) < 2:
        return [next(StratifiedShuffleSplit(1, test_size=0.25, random_state=s).split(y, y)) for s in range(n)], "por espectro"
    vistos, out = set(), []
    for s in range(500):
        tr, va = next(GroupShuffleSplit(1, test_size=0.25, random_state=s).split(y, y, grupos))
        chave = tuple(sorted(set(grupos[va])))
        if chave in vistos or len(np.unique(y[tr])) < n_classes or len(np.unique(y[va])) < n_classes:
            continue
        vistos.add(chave)
        out.append((tr, va))
        if len(out) == n:
            break
    return out, "por grupo"


def _melhor_lr(arq, Z, yi, tr_in, va_in, n_classes, semente):
    melhor = (-1, None, None, None)
    for lr in GRADE_LR:
        m, b, ep = _treinar(arq, Z[tr_in], yi[tr_in], Z[va_in], yi[va_in], n_classes, lr, semente)
        if b > melhor[0]:
            melhor = (b, m, lr, ep)
    return melhor


def _pontuador(modelos):
    """Probabilidade da classe 1 (média entre os modelos), a partir do espectro sem padronizar."""
    @torch.no_grad()
    def pontuar(X_bruto, lote=4096):
        out = []
        for i in range(0, len(X_bruto), lote):
            out.append(np.mean([torch.softmax(m(_tensor((X_bruto[i:i + lote] - mu) / dp)), 1)[:, 1].cpu().numpy()
                                for m, mu, dp in modelos], axis=0))
        return np.concatenate(out)
    return pontuar


def _ajustar(arq, X, yi, tr, g_tr, C, semente, semente_divisao, retreino_final):
    """Treina uma arquitetura com os índices `tr` (validação interna, escolha da taxa de aprendizado e,
    conforme `retreino_final`, retreino ou ensemble). Retorna ([(modelo, mu, dp), ...], registro)."""
    if retreino_final == "ensemble":
        divs_int, tipo = _validacoes_distintas(yi[tr], g_tr, C)
        modelos, lrs, eps, bs = [], [], [], []
        for itr, iva in divs_int:
            tr_in, va_in = tr[itr], tr[iva]
            mu, dp = X[tr_in].mean(0), X[tr_in].std(0) + 1e-8
            Z = (X - mu) / dp
            b, m, lr, ep = _melhor_lr(arq, Z, yi, tr_in, va_in, C, semente)
            modelos.append((m.eval(), mu.copy(), dp.copy()))
            lrs.append(lr); eps.append(ep); bs.append(b)
        return modelos, {"lr": str(lrs), "epoca": str(eps), "bacc_validacao": float(np.mean(bs)),
                         "validacao": f"{tipo} (ensemble de {len(modelos)})"}
    itr, iva, tipo = _validacao_interna(yi[tr], g_tr, C, semente_divisao)
    tr_in, va_in = tr[itr], tr[iva]
    mu, dp = X[tr_in].mean(0), X[tr_in].std(0) + 1e-8
    Z = (X - mu) / dp
    b, m, lr, ep = _melhor_lr(arq, Z, yi, tr_in, va_in, C, semente)
    if retreino_final == "todos":
        del m
        mu, dp = X[tr].mean(0), X[tr].std(0) + 1e-8
        m = _treinar_fixo(arq, (X[tr] - mu) / dp, yi[tr], C, lr, ep, semente)
        tipo = f"{tipo} + retreino com todos"
    return [(m.eval(), mu.copy(), dp.copy())], {"lr": lr, "epoca": ep, "bacc_validacao": b, "validacao": tipo}


def _indices_previstos(modelos, X):
    """Classe prevista (índice): argmax dos logits com um modelo; argmax da soma das probabilidades no ensemble."""
    if len(modelos) == 1:
        m, mu, dp = modelos[0]
        return _prever(m, (X - mu) / dp)
    return np.argmax(sum(_probs(m, (X - mu) / dp) for m, mu, dp in modelos), 1)


def treinar_final(nome, X, y, grupos, classes, semente=0, semente_divisao=0, retreino_final="nenhum"):
    """Rede final para salvar: o mesmo procedimento de uma dobra, agora com TODOS os espectros
    (validação interna por grupo, escolha da taxa de aprendizado, retreino/ensemble conforme a opção).
    Retorna ([(modelo, mu, dp), ...], registro)."""
    arq = ARQUITETURAS[nome]
    mapa = {c: i for i, c in enumerate(classes)}
    yi = np.array([mapa[c] for c in np.asarray(y)])
    return _ajustar(arq, X, yi, np.arange(len(yi)), grupos, len(classes), semente, semente_divisao, retreino_final)


def prever_rede(modelos, X, classes):
    """Predição (rótulos) de uma rede já treinada — usada pela validação externa."""
    return np.array(classes, dtype=object)[_indices_previstos(modelos, np.asarray(X, dtype=float))]


def avaliar_rede(nome, X, y, grupos, classes, divisoes, semente=0, semente_divisao=0, guardar_modelos=False,
                 retreino_final="nenhum"):
    """Avalia uma arquitetura nas divisões externas dadas. Retorna (predições, registros por dobra)
    ou, com `guardar_modelos=True`, (predições, registros por dobra, pontuadores por dobra).

    `retreino_final` (chave `modelos.redes_retreino_final` da configuração):
    - "nenhum" (padrão, usado no TCC): a rede testada é a treinada sem os doadores de validação interna;
    - "todos": escolhe a taxa de aprendizado e a época na validação interna e retreina com TODOS os
      doadores de treino por esse número de épocas;
    - "ensemble": média das probabilidades de redes treinadas em até 3 divisões internas com doadores
      de validação diferentes."""
    if retreino_final not in ("nenhum", "todos", "ensemble"):
        raise ValueError(f"redes_retreino_final desconhecido: {retreino_final!r} (use nenhum, todos ou ensemble)")
    arq = ARQUITETURAS[nome]
    y = np.asarray(y)
    C = len(classes)
    mapa = {c: i for i, c in enumerate(classes)}
    yi = np.array([mapa[c] for c in y])
    pred = np.empty(len(y), dtype=object)
    registros = []
    pontuadores = []
    for k, (tr, te) in enumerate(divisoes):
        t0 = time.time()
        g_tr = None if grupos is None else grupos[tr]
        modelos, reg = _ajustar(arq, X, yi, tr, g_tr, C, semente, semente_divisao, retreino_final)
        pred[te] = np.array(classes, dtype=object)[_indices_previstos(modelos, X[te])]
        registros.append({"dobra": k, "semente": semente, **reg, "tempo_s": time.time() - t0})
        if guardar_modelos:
            pontuadores.append(_pontuador(modelos))
        else:
            del modelos
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    if guardar_modelos:
        return pred, registros, pontuadores
    return pred, registros

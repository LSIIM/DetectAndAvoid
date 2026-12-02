"""
Análise de risco de colisão para câmera frontal fixa no drone
Parâmetros de detecção:

  1. TTC (tempo até a colisão):
     Se a caixa cresce a uma taxa  e = d(ln tamanho)/dt  [1/s], o alvo chega na câmera em
     TTC = 1 / e  segundos

  2. CBDR (Constant Bearing Decreasing Range):

         m = |velocidade do centro da caixa| / |velocidade de crescimento da caixa|

     m < 1  -> a trajetória passa por cima da câmera (colisão)
     m = 5  -> o alvo passa a ~5 tamanhos dele mesmo de distância
     Não importa se o alvo está no centro da imagem ou no canto, o que indica colisão é o 
     centro da caixa andar pouco em comparação com o quanto ela cresce

  Alerta: expansão (acima do ruído) e TTC < ttcAlert e m < missThreshold

Robustez contra as falhas do YOLO:
  - as taxas vêm de um ajuste de reta (com rejeição de outliers) sobre ~1 s de histórico,
    e não da diferença entre dois frames;
  - a expansão só conta se for estatisticamente maior que o ruído medido no próprio alvo;
  - largura e altura precisam concordar e a caixa precisa continuar crescendo;
  - caixas duplicadas do mesmo drone são juntadas, e caixas encostadas na borda da imagem 
    não entram na conta;
  - o risco precisa persistir por um tempo mínimo antes de virar alerta

"""

import cv2
import numpy as np
from collections import deque

ANALISANDO = "ANALISANDO"   # histórico ainda curto para opinar
SEGURO = "SEGURO"           # não está se aproximando (ou o TTC ainda é grande)
PASSANDO = "PASSANDO"       # está se aproximando, mas a trajetória passa longe da câmera
ATENCAO = "ATENCAO"         # rota de colisão, mas ainda tem tempo
COLISAO = "COLISAO"         # rota de colisão e TTC abaixo do limite de alerta

STATE_COLORS = {
    ANALISANDO: (160, 160, 160),   # cinza
    SEGURO: (0, 255, 0),           # verde
    PASSANDO: (0, 255, 255),       # amarelo
    ATENCAO: (0, 165, 255),        # laranja
    COLISAO: (0, 0, 255),          # vermelho
}

def boxCenter(box):
    x1, y1, x2, y2 = box
    return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0])

def boxSize(box):
    """Tamanho da caixa: média geométrica de largura e altura, sqrt(w * h)"""
    x1, y1, x2, y2 = box
    return float(np.sqrt(max(x2 - x1, 1.0) * max(y2 - y1, 1.0)))

def boxIoU(a, b):
    """Sobreposição entre duas caixas: área da interseção / área da união (0 a 1)"""
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0

def mergeDuplicateBoxes(boxes, iouThreshold=0.6):
    """O YOLO/ByteTrack às vezes devolve duas caixas para o mesmo drone (junta as muito sobrepostas)"""
    merged = []
    for box in boxes:
        for i, other in enumerate(merged):
            if boxIoU(box, other) > iouThreshold:
                merged[i] = (box + other) / 2.0
                break
        else:
            merged.append(box)
    return np.array(merged, dtype=np.float64).reshape(-1, 4)

def robustLineFit(times, values, outlierSigma=3.0):
    """
    Ajusta a reta valor = a + b * tempo usando mínimos quadrados, descartando outliers
    (frames em que o YOLO erra caixa), considerando tamanho da caixa no tempo

    Retorna (b, erroDeB, tempoMedio):
        b          -> inclinação: quanto o valor muda por segundo
        erroDeB    -> erro padrão da inclinação (incerteza causada pelo ruído das medidas)
        tempoMedio -> instante "central" das amostras; é nesse instante que a inclinação vale
    """
    t = np.asarray(times, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)

    # reta (mínimos quadrados)
    def fit(t, y):
        tMean = t.mean()
        dt = t - tMean
        sxx = np.sum(dt ** 2)
        slope = np.sum(dt * (y - y.mean())) / sxx # inclinação/taxa de expansão percentual da caixa
        residuals = y - y.mean() - slope * dt # quanto ficou abaixo ou acima
        return slope, residuals, tMean, sxx

    slope, residuals, tMean, sxx = fit(t, y)

    # anomalias (ponto muito longe da reta comparado ao espalhamento típico (desvio robusto pela mediana))
    robustSigma = 1.4826 * np.median(np.abs(residuals)) # espalhamento típico dos pontos em volta da reta, 1.4826 converte para a escala do desvio padrão
    inliers = np.abs(residuals) <= outlierSigma * robustSigma + 1e-9 # 1e-9 para que pontos perfeitos não sejam outliers
    if 4 <= inliers.sum() < len(t):
        slope, residuals, tMean, sxx = fit(t[inliers], y[inliers])

    slopeError = np.sqrt(np.sum(residuals ** 2) / max(len(residuals) - 2, 1) / sxx) # quanto dá para confiar no slope/a inclinação pode variar por conta da anomalia

    # ruído correlacionado no tempo (o erro da caixa vai de um frame para o outro, ainda mais depois do ByteTrack) vale por menos amostras independentes
    rho = np.sum(residuals[1:] * residuals[:-1]) / max(np.sum(residuals ** 2), 1e-12)
    rho = float(np.clip(rho + (1 + 4 * rho) / len(residuals), 0.0, 0.9)) # correlação entre resíduos vizinhos (+ correção do viés de séries curtas)
    slopeError *= np.sqrt((1 + rho) / (1 - rho))
    return slope, slopeError, tMean # tMean é o instante em que a taxa vale

class TrackedTarget:
    """Um alvo acompanhado ao longo do tempo (histórico da caixa do YOLO e resultado da análise)"""

    def __init__(self, ID, box, now):
        self.ID = ID
        self.box = box                         # última caixa detectada
        self.center = boxCenter(box)           # último centro
        self.recentSizes = deque([boxSize(box)], maxlen=7)
        self.lastSeen = now
        self.velocity = np.zeros(2)            # [px/s] velocidade do centro na imagem

        # histórico usado nos ajustes de reta
        self.times = deque()
        self.centers = deque()
        self.logWidths = deque()
        self.logHeights = deque()

        # resultado da análise
        self.state = ANALISANDO
        self.ttc = np.inf                      # [s]
        self.missDistance = np.inf             # [tamanhos do alvo]
        self.dangerTime = 0.0                  # [s] tempo acumulado em COLISAO

    @property
    def typicalSize(self):
        """Tamanho recente "de verdade", a mediana ignora uma caixa isolada muito errada"""
        return float(np.median(self.recentSizes))

    def predictCenter(self, now):
        return self.center + self.velocity * (now - self.lastSeen)

    def update(self, box, now, isReliable):
        self.box = box
        self.center = boxCenter(box)
        self.recentSizes.append(boxSize(box))
        self.lastSeen = now
        if isReliable:
            x1, y1, x2, y2 = box
            self.times.append(now)
            self.centers.append(self.center)
            self.logWidths.append(np.log(max(x2 - x1, 1.0)))
            self.logHeights.append(np.log(max(y2 - y1, 1.0)))

    def forgetOlderThan(self, minTime):
        while self.times and self.times[0] < minTime:
            self.times.popleft()
            self.centers.popleft()
            self.logWidths.popleft()
            self.logHeights.popleft()

class CollisionAvoidanceAnalyzer:
    """
    Decide, para cada drone detectado pelo YOLO, se ele está em rota de colisão e em quanto tempo
    """

    def __init__(self, clusters=5, fps=30,
                 ttcAlert=3.0,
                 ttcWarning=6.0,
                 missThreshold=5.0,
                 historySeconds=1.0,
                 minHistorySeconds=0.4,
                 confidence=2.5,
                 confirmSeconds=0.2,
                 alertHoldSeconds=1.0):
        """
        Args:
            fps: FPS do vídeo/câmera
            ttcAlert: [s] rota de colisão com TTC abaixo disso -> ALERTA (vermelho)
            ttcWarning: [s] rota de colisão com TTC abaixo disso -> ATENÇÃO (laranja)
            missThreshold: [tamanhos do alvo] distância que o drone irá passar em relação 
                            ao centro da câmera, passagem prevista mais perto que isso = rota de colisão
            historySeconds: [s] janela de histórico usada nos ajustes de reta
            minHistorySeconds: [s] histórico mínimo antes de opinar sobre um alvo
            confidence: a expansão precisa ser maior que confidence x (erro padrão dela)
            confirmSeconds: [s] o risco precisa persistir isso antes de disparar o alerta
            alertHoldSeconds: [s] o alerta fica na tela por isso depois do último risco confirmado
        """
        self.fps = max(1.0, float(fps))

        # limiares de decisão
        self.ttcAlert = ttcAlert
        self.ttcWarning = ttcWarning
        self.missThreshold = missThreshold

        # estimativa
        self.historySeconds = historySeconds
        self.minHistorySeconds = minHistorySeconds
        self.minSamples = 6                  # mínimo de detecções na janela
        self.confidence = confidence
        self.borderMargin = 3                # [px] caixa a menos disso da borda = alvo cortado

        # associação das caixas entre frames
        self.gateSizes = 2.5                 # raio de busca, em tamanhos do alvo
        self.minGateFraction = 0.05          # raio mínimo, em fração da altura da imagem
        self.trackTimeoutSeconds = 0.5       # [s] sem detecção por mais que isso -> esquece o alvo

        # alerta
        self.confirmSeconds = confirmSeconds
        self.alertHoldSeconds = alertHoldSeconds

        self.targets = {}                    # ID -> TrackedTarget
        self.visibleTargets = []             # alvos detectados no último frame
        self.nextID = 0
        self.frameIndex = 0
        self.now = 0.0                       # [s] tempo do vídeo no frame atual
        self.alertUntil = -np.inf
        self.alertTTC = np.inf
        self.alertTime = 0.0

    @property
    def alertActive(self):
        return self.now <= self.alertUntil

    def analyzeAndDraw(self, frame, trackingData, boxes=None):
        """
        Args:
            frame: frame BGR (já redimensionado)
            trackingData: pontos do fluxo óptico dentro das caixas
            boxes: caixas do YOLO (N, 4) no formato x1, y1, x2, y2
        Returns:
            frame com o HUD desenhado
        """
        self.now = self.frameIndex / self.fps        # tempo do vídeo
        self.frameIndex += 1
        boxes = np.empty((0, 4)) if boxes is None or len(boxes) == 0 else \
            mergeDuplicateBoxes(np.asarray(boxes, dtype=np.float64).reshape(-1, 4))
        height, width = frame.shape[:2]

        # associa cada caixa a um alvo, atualiza o histórico e analisa
        self.visibleTargets = []
        for target, box in self._matchBoxes(boxes, height):
            isReliable = not self._touchesBorder(box, width, height)   # alvo cortado = tamanho falso
            target.update(box, self.now, isReliable)
            target.forgetOlderThan(self.now - self.historySeconds)
            self._analyzeTarget(target)
            self._updateAlert(target)
            self.visibleTargets.append(target)

        # esquece alvos que sumiram
        self.targets = {ID: t for ID, t in self.targets.items()
                        if self.now - t.lastSeen <= self.trackTimeoutSeconds}

        return self._draw(frame, trackingData)

    def _matchBoxes(self, boxes, frameHeight):
        """
        Associa as caixas do frame aos alvos já conhecidos
        Cada alvo prevê onde deveria estar agora (último centro + velocidade * tempo), uma caixa
        perto dessa previsão (raio proporcional ao tamanho do alvo) e de tamanho parecido é
        candidata e os pares mais parecidos são casados primeiro. Caixas que sobram viram alvos novos
        """
        minGate = self.minGateFraction * frameHeight
        candidates = []
        for j, box in enumerate(boxes):
            center, size = boxCenter(box), boxSize(box)
            for target in self.targets.values():
                distance = np.linalg.norm(center - target.predictCenter(self.now))
                gate = max(minGate, self.gateSizes * target.typicalSize)
                sizeRatio = size / target.typicalSize
                if distance < gate and 0.5 < sizeRatio < 2.0:
                    cost = distance / gate + abs(np.log(sizeRatio))     # perto e de tamanho parecido
                    if len(target.times) < self.minSamples:
                        cost += 0.2                                     # na dúvida, continua o alvo mais antigo
                    candidates.append((cost, j, target.ID))

        matched = {}                                   # índice da caixa -> alvo
        usedIDs = set()
        for _, j, ID in sorted(candidates):            # pares mais parecidos primeiro
            if j not in matched and ID not in usedIDs:
                matched[j] = self.targets[ID]
                usedIDs.add(ID)

        pairs = []
        for j, box in enumerate(boxes):
            if j not in matched:                       # caixa nova -> alvo novo
                matched[j] = TrackedTarget(self.nextID, box, self.now)
                self.targets[self.nextID] = matched[j]
                self.nextID += 1
            pairs.append((matched[j], box))
        return pairs

    def _touchesBorder(self, box, width, height):
        x1, y1, x2, y2 = box
        m = self.borderMargin
        return x1 <= m or y1 <= m or x2 >= width - 1 - m or y2 >= height - 1 - m

    def _analyzeTarget(self, target):
        """Atualiza target.state, target.ttc, target.missDistance e target.velocity"""
        target.state, target.ttc, target.missDistance = ANALISANDO, np.inf, np.inf

        times = np.array(target.times)
        if len(times) < self.minSamples or times[-1] - times[0] < self.minHistorySeconds:
            return

        # velocidade do centro na imagem [px/s]
        centers = np.array(target.centers)
        vx, _, _ = robustLineFit(times, centers[:, 0])
        vy, _, _ = robustLineFit(times, centers[:, 1])
        target.velocity = np.array([vx, vy])

        # taxa de expansão e = d(ln tamanho)/dt [1/s], medida na largura e na altura
        rateW, errorW, tMeanW = robustLineFit(times, target.logWidths)
        rateH, errorH, tMeanH = robustLineFit(times, target.logHeights)
        errorW, errorH = max(errorW, 1e-6), max(errorH, 1e-6)
        tMean = (tMeanW + tMeanH) / 2.0

        # largura e altura precisam crescer na mesma proporção
        if abs(rateW - rateH) > 3.0 * np.hypot(errorW, errorH): # se o quanto as duas taxas diferem for maior que 3 * erro
            # se discordam usam a menor taxa
            expansion, expansionError = (rateW, errorW) if rateW < rateH else (rateH, errorH)
        else:
            # se concordam são combinadas, dando mais peso à mais precisa
            weightW, weightH = 1.0 / errorW ** 2, 1.0 / errorH ** 2
            expansion = (weightW * rateW + weightH * rateH) / (weightW + weightH)
            expansionError = 1.0 / np.sqrt(weightW + weightH)

        if expansion <= self.confidence * expansionError: # crescimento precisa ser maior que 2.5 * erro
            target.state = SEGURO
            return

        # tem que continuar crescendo
        logSizes = np.add(target.logWidths, target.logHeights) / 2.0 # ln(sqrt(w*h)), tamanho da caixa
        recent = times >= times[-1] - self.historySeconds / 2.0
        if recent.sum() >= self.minSamples: # pelo menos 6 frames na metade recente
            recentRate, _, _ = robustLineFit(times[recent], logSizes[recent])
            if recentRate < 0.5 * expansion: # taxa cresce a menos da metade do ritmo do último segundo
                target.state = SEGURO
                return

        # TTC = 1/e, a reta mede a taxa no meio da janela (tMean) então desconta-se o tempo que já passou
        target.ttc = max(0.0, 1.0 / expansion - (self.now - tMean))

        # distância de passagem prevista [tamanhos do alvo]
        # velocidade do centro [px/s] / velocidade com que a caixa cresce [px/s]
        typicalSize = np.exp(np.mean(logSizes)) # sqrt(w*h)
        target.missDistance = np.linalg.norm(target.velocity) / (expansion * typicalSize)

        # classificação
        onCollisionCourse = target.missDistance < self.missThreshold
        if onCollisionCourse and target.ttc < self.ttcAlert:
            target.state = COLISAO
        elif onCollisionCourse and target.ttc < self.ttcWarning:
            target.state = ATENCAO
        elif target.ttc < self.ttcWarning:
            target.state = PASSANDO
        else:
            target.state = SEGURO

    def _updateAlert(self, target):
        """
        Tempo acumulado de perigo, sobe enquanto o alvo está em COLISAO e desce quando não está 
        Um frame ruim isolado não dispara nada e uma piscada isolada não zera a contagem
        """
        frameTime = 1.0 / self.fps
        if target.state == COLISAO:
            target.dangerTime = min(target.dangerTime + frameTime, 2 * self.confirmSeconds) # adiciona o tempo de um frame ou congela o contador em 0,4s
        else:
            target.dangerTime = max(target.dangerTime - frameTime, 0.0) # diminui o tempo de um frame ou congela o contador em 0s

        if target.state == COLISAO and target.dangerTime >= self.confirmSeconds:
            self.alertUntil = self.now + self.alertHoldSeconds
            self.alertTTC = target.ttc
            self.alertTime = self.now

    def _draw(self, frame, trackingData):
        hud = frame.copy()
        h, w = hud.shape[:2]

        # mira central da câmera (+)
        cv2.drawMarker(hud, (w // 2, h // 2), (255, 255, 0), cv2.MARKER_CROSS, 20, 2)

        # pontos do fluxo óptico dentro das caixas
        if trackingData is not None:
            for x, y in trackingData.get('positions', []):
                cv2.circle(hud, (int(x), int(y)), 2, (0, 255, 255), -1)

        for target in self.visibleTargets:
            self._drawTarget(hud, target)

        if self.alertActive:
            self._drawAlert(hud)
        return hud

    def _drawTarget(self, hud, target):
        x1, y1, x2, y2 = map(int, target.box)
        color = STATE_COLORS[target.state]
        cv2.rectangle(hud, (x1, y1), (x2, y2), color, 2)

        label = f"ID:{target.ID} {target.state}"
        if np.isfinite(target.ttc):
            label += f" TTC:{target.ttc:.1f}s passa:{min(target.missDistance, 99):.1f}x"
        cv2.putText(hud, label, (x1, max(15, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

        # seta: para onde o centro do alvo vai no próximo meio segundo
        if target.state != ANALISANDO:
            step = target.velocity * 0.5
            length = np.linalg.norm(step)
            if length >= 3.0:
                step *= min(1.0, 60.0 / length)
                start = boxCenter(target.box)
                cv2.arrowedLine(hud, tuple(start.astype(int)), tuple((start + step).astype(int)),
                                (255, 0, 255), 2, tipLength=0.3)

    def _drawAlert(self, hud):
        text = "RISCO DE COLISAO"
        ttc = self.alertTTC - (self.now - self.alertTime)      # contagem regressiva desde a última medida
        if ttc > 0:
            text += f"  TTC {ttc:.1f}s"
        h, w = hud.shape[:2]
        cv2.rectangle(hud, (0, 0), (w - 1, h - 1), (0, 0, 255), 6)
        cv2.putText(hud, text, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3, cv2.LINE_AA)

    def cleanup(self):
        self.targets.clear()
        self.visibleTargets = []
        self.nextID = 0
        self.frameIndex = 0
        self.now = 0.0
        self.alertUntil = -np.inf
        self.alertTTC = np.inf

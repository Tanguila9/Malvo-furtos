import collections
import cv2
import numpy as np
import torch
from ultralytics import YOLO

import sys, os
sys.path.append(os.path.dirname(__file__))
from stgnf import STGCNClassifier


# ─────────────────────────────────────────────
# Skeleton COCO
# ─────────────────────────────────────────────

SKELETON_EDGES = [
    (0,1),(0,2),(1,3),(2,4),(5,6),(5,7),(7,9),
    (6,8),(8,10),(5,11),(6,12),(11,12),(11,13),
    (13,15),(12,14),(14,16)
]


class ShopliftingDetector:

    def __init__(self,
                 model_path="stgcn_classifier.pt",
                 pose_model_path="yolov8s-pose.pt",
                 device=None,
                 sequence_length=16,
                 threshold=0.12,
                 window_size=10,
                 alert_ratio=0.20):
        """
        model_path      — caminho para stgcn_classifier.pt
        pose_model_path — caminho para yolov8s-pose.pt
        device          — "cuda" ou "cpu" (auto se None)
        sequence_length — janela temporal (32, igual ao treino)
        threshold       — prob mínima por janela para contar como positivo
        window_size     — nº de janelas recentes a considerar
        alert_ratio     — fração mínima de positivos para disparar alerta (0.30 = 30%)
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        self.pose_model = YOLO(pose_model_path)

        self.classifier = STGCNClassifier(latent_dim=64, dropout=0.3).to(self.device)
        self.classifier.load_state_dict(
            torch.load(model_path, map_location=self.device))
        self.classifier.eval()

        self.sequence_length = sequence_length
        self.threshold       = threshold
        self.window_size     = window_size
        self.alert_ratio     = alert_ratio

        # Estado interno
        self.frame_buffer   = collections.deque(maxlen=sequence_length)
        self.recent_alerts  = collections.deque(maxlen=window_size)
        self.last_prob      = 0.0
        self.is_alert       = False

        print(f"Detector de furto pronto — device: {self.device}")

    # ─────────────────────────────────────────
    # API principal
    # ─────────────────────────────────────────

    def process_frame(self, frame):
        """
        Recebe um frame BGR do OpenCV.
        Retorna (annotated_frame, prob, alert):
            annotated_frame — frame com skeleton e overlay desenhados
            prob            — float [0,1], probabilidade de shoplifting
            alert           — bool, True se alerta ativo
        """
        annotated = frame.copy()

        # Extrai pose
        results  = self.pose_model(frame, verbose=False)
        kps_list = results[0].keypoints.xy.cpu().numpy()

        kps = self._select_main_person(list(kps_list))
        if kps is None:
            kps_normalized = np.zeros((17, 2), dtype=np.float32)
        else:
            kps_normalized = self._normalize_keypoints(kps).astype(np.float32)

        self.frame_buffer.append(kps_normalized)

        # Inferência quando buffer está cheio
        if len(self.frame_buffer) == self.sequence_length:
            seq    = np.stack(self.frame_buffer)
            tensor = torch.tensor(seq, dtype=torch.float32) \
                         .unsqueeze(0).to(self.device)
            with torch.no_grad():
                self.last_prob = self.classifier.predict_proba(tensor).item()

            # Acumula resultado na janela deslizante
            self.recent_alerts.append(self.last_prob >= self.threshold)

            # Alerta se >= alert_ratio das janelas recentes forem positivas
            if len(self.recent_alerts) > 0:
                ratio      = sum(self.recent_alerts) / len(self.recent_alerts)
                self.is_alert = ratio >= self.alert_ratio

        # Desenha skeleton e overlay
        self._draw_skeleton(annotated, kps_list)
        self._draw_overlay(annotated)

        return annotated, self.last_prob, self.is_alert

    def reset(self):
        """Limpa o estado — usar quando muda de câmera ou de cena."""
        self.frame_buffer.clear()
        self.recent_alerts.clear()
        self.last_prob = 0.0
        self.is_alert  = False

    @property
    def buffer_ready(self):
        return len(self.frame_buffer) == self.sequence_length

    # ─────────────────────────────────────────
    # Pré-processamento — igual ao treino
    # ─────────────────────────────────────────

    def _select_main_person(self, kps_list):
        if len(kps_list) == 0:
            return None
        if len(kps_list) == 1:
            return np.array(kps_list[0])
        best, best_area = None, -1
        for kps in kps_list:
            kps     = np.array(kps)
            visible = kps[(kps[:, 0] > 0) & (kps[:, 1] > 0)]
            if len(visible) < 2:
                continue
            area = (visible[:, 0].max() - visible[:, 0].min()) * \
                   (visible[:, 1].max() - visible[:, 1].min())
            if area > best_area:
                best_area = area
                best = kps
        return best

    def _normalize_keypoints(self, kps):
        visible = kps[(kps[:, 0] > 0) & (kps[:, 1] > 0)]
        if len(visible) == 0:
            return kps
        center = visible.mean(axis=0)
        scale  = visible.std() + 1e-6
        return (kps - center) / scale

    # ─────────────────────────────────────────
    # Visualização
    # ─────────────────────────────────────────

    def _draw_overlay(self, frame):
        h, w     = frame.shape[:2]
        buf_len  = len(self.frame_buffer)
        prob     = self.last_prob
        ratio    = sum(self.recent_alerts) / max(len(self.recent_alerts), 1)

        # Painel de fundo
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (320, 80), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        # Barra de probabilidade
        bar_color = (0, 0, 255) if prob >= self.threshold else (0, 200, 0)
        cv2.rectangle(frame, (10, 10), (310, 28), (60, 60, 60), -1)
        cv2.rectangle(frame, (10, 10), (10 + int(300 * min(prob, 1.0)), 28),
                      bar_color, -1)
        cv2.putText(frame, f"P(shoplifting): {prob:.3f}",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        # Barra de ratio da janela deslizante
        ratio_color = (0, 0, 255) if self.is_alert else (0, 180, 255)
        cv2.rectangle(frame, (10, 35), (310, 50), (60, 60, 60), -1)
        cv2.rectangle(frame, (10, 35), (10 + int(300 * ratio), 50),
                      ratio_color, -1)
        cv2.putText(frame, f"Janela: {ratio*100:.0f}%  Buffer: {buf_len}/{self.sequence_length}",
                    (10, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

        # Alerta
        if self.is_alert:
            cv2.rectangle(frame, (0, 0), (frame.shape[1], frame.shape[0]),
                          (0, 0, 255), 6)
            cv2.putText(frame, "! SHOPLIFTING DETETADO",
                        (w // 2 - 180, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    def _draw_skeleton(self, frame, kps_list):
        for kps in kps_list:
            for x, y in kps:
                if x > 0 and y > 0:
                    cv2.circle(frame, (int(x), int(y)), 4, (0, 255, 255), -1)
            for a, b in SKELETON_EDGES:
                xa, ya = kps[a]
                xb, yb = kps[b]
                if xa > 0 and ya > 0 and xb > 0 and yb > 0:
                    cv2.line(frame, (int(xa), int(ya)), (int(xb), int(yb)),
                             (0, 200, 200), 2)
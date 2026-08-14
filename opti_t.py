from collections import deque
import numpy as np
import torch

# ============================================================
# CLASSIFICADOR OPTIMIZADO
# ============================================================
class OptimizedDetector:
    def __init__(self, model, device, sequence_length=16):
        self.model = model
        self.device = device
        self.sequence_length = sequence_length
        
        # Buffers
        self.pose_buffer = deque(maxlen=sequence_length)
        self.long_term_buffer = deque(maxlen=48)       # ~7 segundos a 7 FPS
        self.pred_buffer = deque(maxlen=10)            # ~1.4 segundos de classificações
        self.conf_buffer = deque(maxlen=10)
        
        # Índices
        self.UPPER_BODY_IDX = [0, 5, 6, 7, 8, 9, 10, 11, 12]  # 9 pontos
        
        self.threshold_furto = 0.5
        self.person_threshold = 0.5          # % mínima de frames com pessoa
        self.min_wrist_max_speed = 0.15
        self.immobility_threshold = 0.06     # Velocidade média abaixo disto = imóvel
        
    def has_person(self, pose_seq):
        """Verifica se há pessoa presente na sequência."""
        if len(pose_seq) == 0:
            return False
        valid_frames = 0
        for pose in pose_seq:
            if np.sum(pose[:, 0] != 0) >= 3:
                valid_frames += 1
        return (valid_frames / len(pose_seq)) >= self.person_threshold

    def is_static(self, pose_seq):
        """Detecta se a pessoa está praticamente imóvel."""
        if len(pose_seq) < 2:
            return True
        # Deslocamento total de cada ponto entre primeiro e último frame
        diffs = np.linalg.norm(pose_seq[-1] - pose_seq[0], axis=-1)
        # Média do deslocamento de todos os pontos
        avg_displacement = np.mean(diffs)
        return avg_displacement < self.immobility_threshold

    def normalize_pose(self, kps):
        kps = kps[self.UPPER_BODY_IDX].copy()
        nariz = kps[0]
        ombro_esq, ombro_dir = kps[1], kps[2]
        quadril_esq, quadril_dir = kps[7], kps[8]

        pontos_validos = []
        for p in [nariz, ombro_esq, ombro_dir, quadril_esq, quadril_dir]:
            if p[0] > 0 and p[1] > 0:
                pontos_validos.append(p)

        if len(pontos_validos) == 0:
            return np.zeros((9, 2))

        centro = np.mean(pontos_validos, axis=0)
        kps = kps - centro

        if ombro_esq[0] > 0 and ombro_dir[0] > 0:
            escala = np.linalg.norm(ombro_esq - ombro_dir)
            if escala > 1e-6:
                kps = kps / escala
        return kps

    def classify_sequence(self, poses):
        """Classifica uma sequência de poses normalizadas (lista de 16 arrays 9x2)."""
        kps_array = np.array(poses)  # (16, 9, 2)

        # Velocidade
        vel_array = np.zeros_like(kps_array)
        vel_array[1:] = kps_array[1:] - kps_array[:-1]
        vel_array[0] = vel_array[1]

        # Achatar
        kps_flat = kps_array.reshape(self.sequence_length, -1)
        vel_flat = vel_array.reshape(self.sequence_length, -1)
        combined = np.concatenate([kps_flat, vel_flat], axis=-1)

        input_tensor = torch.tensor(combined, dtype=torch.float32).unsqueeze(0).to(self.device)

        self.model.eval()
        with torch.no_grad():
            output = self.model(input_tensor)
            prob = torch.softmax(output, dim=1)
            pred = output.argmax(1).item()
            conf = prob[0][pred].item()

        return pred, conf

    def update(self, kps_raw):
        """Adiciona uma nova pose e retorna a classificação optimizada."""
        kps_norm = self.normalize_pose(kps_raw)
        self.pose_buffer.append(kps_norm)
        self.long_term_buffer.append(kps_norm)
        
        if len(self.pose_buffer) < self.sequence_length:
            return "COLETANDO", 0.0, [0.5, 0.5]

        # Verifica presença humana
        if not self.has_person(list(self.pose_buffer)):
            self.pred_buffer.append(0)
            self.conf_buffer.append(1.0)
            return "SEM_PESSOA", 1.0, [1.0, 0.0]


        # Filtro de imobilidade
        if self.is_static(np.array(list(self.pose_buffer))):
            pred = 0
            conf = 0.95
        else:
            # Classificação primária (16 frames)
            pred, conf = self.classify_sequence(list(self.pose_buffer))

            # Classificação de longo prazo (se disponível)
            if len(self.long_term_buffer) >= 32:
                long_poses = list(self.long_term_buffer)[-32:]
                indices = np.linspace(0, 31, self.sequence_length, dtype=int)
                long_poses = [long_poses[i] for i in indices]
                pred_long, conf_long = self.classify_sequence(long_poses)

                # Fusão: dá mais peso ao contexto longo se ele tiver alta confiança
                if pred_long == 1 and conf_long > 0.6:
                    pred = 1
                    conf = (conf + conf_long) / 2

            # Aplica threshold calibrado
            if pred == 1 and conf < self.threshold_furto:
                pred = 0
                conf = 1.0 - conf

        # Suavização temporal (votação majoritária)
        self.pred_buffer.append(pred)
        self.conf_buffer.append(conf)

        if len(self.pred_buffer) >= 7:
            furto_votes = sum(self.pred_buffer)
            if furto_votes >= 4:
                confs_furto = [c for p, c in zip(self.pred_buffer, self.conf_buffer) if p == 1]
                avg_conf = np.mean(confs_furto) if confs_furto else 0.0
                final_pred = "FURTO"
                final_conf = avg_conf
                final_probs = [1-avg_conf, avg_conf]
            else:
                avg_conf = np.mean([c for p, c in zip(self.pred_buffer, self.conf_buffer) if p == 0])
                final_pred = "NORMAL"
                final_conf = avg_conf
                final_probs = [avg_conf, 1-avg_conf]
        else:
            final_pred = "PROCESSANDO"
            final_conf = conf
            final_probs = [1-conf, conf] if pred == 1 else [conf, 1-conf]

        return final_pred, final_conf, final_probs
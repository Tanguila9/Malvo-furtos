class OptimizedDetector:
    def __init__(self, model, device, sequence_length=16):
        self.model = model
        self.device = device
        self.sequence_length = sequence_length
        
        # Buffers
        self.pose_buffer = deque(maxlen=sequence_length)
        self.long_term_buffer = deque(maxlen=48)  # ~7 segundos a 7 FPS
        self.pred_buffer = deque(maxlen=7)        # ~1 segundo de classificações
        self.conf_buffer = deque(maxlen=7)
        
        # Thresholds
        self.threshold_furto = 0.76      # Confiança mínima para considerar furto
        self.person_threshold = 0.5      # % mínima de frames com pessoa
        
    def has_person(self, pose_seq):
        """Verifica se há pessoa presente na sequência."""
        if len(pose_seq) == 0:
            return False
        valid_frames = 0
        for pose in pose_seq:
            # Pelo menos 3 pontos com coordenadas não-zero
            if np.sum(pose[:, 0] != 0) >= 3:
                valid_frames += 1
        return (valid_frames / len(pose_seq)) >= self.person_threshold
    
    def classify_sequence(self, poses):
        """Classifica uma sequência de poses (lista de 16 arrays 7x2)."""
        kps_array = np.array(poses)  # (16, 7, 2)
        
        # Velocidade
        vel_array = np.zeros_like(kps_array)
        vel_array[1:] = kps_array[1:] - kps_array[:-1]
        vel_array[0] = vel_array[1]
        
        # Achatar e concatenar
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
    
    def update(self, pose):
        """Adiciona uma nova pose e retorna a classificação atual."""
        self.pose_buffer.append(pose)
        self.long_term_buffer.append(pose)
        
        if len(self.pose_buffer) < self.sequence_length:
            return "COLETANDO", 0.0, [0.5, 0.5]
        
        # Verifica presença humana
        if not self.has_person(list(self.pose_buffer)):
            # Sem pessoa -> força NORMAL com alta confiança
            self.pred_buffer.append(0)
            self.conf_buffer.append(1.0)
            return "SEM_PESSOA", 1.0, [1.0, 0.0]
        
        # Classificação primária (16 frames)
        pred, conf = self.classify_sequence(list(self.pose_buffer))
        probs = [1-conf, conf] if pred == 1 else [conf, 1-conf]  # simplificado
        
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
                probs = [1-conf, conf]
        
        # Suavização temporal (votação majoritária)
        self.pred_buffer.append(pred)
        self.conf_buffer.append(conf)
        
        if len(self.pred_buffer) >= 5:
            furto_votes = sum(self.pred_buffer)
            if furto_votes >= 3:
                avg_conf = np.mean([c for p, c in zip(self.pred_buffer, self.conf_buffer) if p == 1])
                final_pred = "FURTO"
                final_conf = avg_conf
                final_probs = [1-avg_conf, avg_conf]
            else:
                avg_conf = np.mean([c for p, c in zip(self.pred_buffer, self.conf_buffer) if p == 0])
                final_pred = "NORMAL"
                final_conf = avg_conf
                final_probs = [avg_conf, 1-avg_conf]
        else:
            # Ainda não tem histórico suficiente
            final_pred = "PROCESSANDO"
            final_conf = conf
            final_probs = probs
        
        return final_pred, final_conf, final_probs





#====================================================================
# CÓDIGO PARA CAPTURAR O NÍVEL DE CONFIANÇA E A VELOCIDADE DOS VÍDEOS
#====================================================================


import cv2
import torch
import numpy as np
from ultralytics import YOLO
from collections import deque
import pandas as pd
import os

def compute_wrist_speed(pose_seq):
    if pose_seq.size == 0 or np.all(pose_seq == 0):
        return 0.0
    wrists = pose_seq[:, 5:7, :]
    diffs = np.diff(wrists, axis=0)
    if diffs.size == 0:
        return 0.0
    speeds = np.linalg.norm(diffs, axis=-1)
    return np.max(speeds) if speeds.size > 0 else 0.0


def collect_speeds(video_folder, model, device, label):
    yolo_pose = YOLO("yolov8s-pose.pt")
    UPPER_BODY_IDX = [0, 5, 6, 7, 8, 9, 10]
    records = []
    
    for video_file in os.listdir(video_folder):
        if not video_file.endswith('.mp4'):
            continue

        print(f"Processando: {video_file}")
        video_path = os.path.join(video_folder, video_file)

        cap = cv2.VideoCapture(video_path)
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        frame_skip = max(int(original_fps / 7), 1)
        detector = OptimizedDetector(model, device, sequence_length=16)
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_count % frame_skip == 0:
                results = yolo_pose(frame, verbose=False)
                if len(results[0].keypoints) > 0:
                    kps = results[0].keypoints.xy.cpu().numpy()[0]
                    # Normalização (igual ao treino)
                    kps_norm = kps[UPPER_BODY_IDX].copy()
                    nariz = kps_norm[0]
                    ombro_esq, ombro_dir = kps_norm[1], kps_norm[2]
                    pontos_validos = []
                    if nariz[0]>0 and nariz[1]>0: pontos_validos.append(nariz)
                    if ombro_esq[0]>0 and ombro_esq[1]>0: pontos_validos.append(ombro_esq)
                    if ombro_dir[0]>0 and ombro_dir[1]>0: pontos_validos.append(ombro_dir)
                    if len(pontos_validos) > 0:
                        centro = np.mean(pontos_validos, axis=0)
                        kps_norm = kps_norm - centro
                        if ombro_esq[0]>0 and ombro_dir[0]>0:
                            escala = np.linalg.norm(ombro_esq - ombro_dir)
                            if escala > 0:
                                kps_norm = kps_norm / escala
                        
                        pred, conf, probs = detector.update(kps_norm)
                        
                        # Se predisse FURTO, calcula velocidade
                        if pred == "FURTO" and len(detector.pose_buffer) == 16:
                            kps_array = np.array(list(detector.pose_buffer))
                            speed = compute_wrist_speed(kps_array)
                            records.append({
                                'video': video_file,
                                'frame': frame_count,
                                'true_label': label,
                                'confidence': conf,
                                'wrist_speed': speed
                            })
                else:
                    detector.update(np.zeros((7,2)))
            frame_count += 1
        cap.release()
    return pd.DataFrame(records)


def collect_confidences(video_folder, model, device, label):
    """
    Percorre vídeos de uma classe (0=Normal, 1=Furto) e coleta
    todas as confianças das predições.
    """
    yolo_pose = YOLO("yolov8s-pose.pt")
    UPPER_BODY_IDX = [0, 5, 6, 7, 8, 9, 10]
    
    records = []
    
    for video_file in os.listdir(video_folder):
        if not video_file.endswith('.mp4'):
            continue

        print(f"Processando: {video_file}")
            
        video_path = os.path.join(video_folder, video_file)
        cap = cv2.VideoCapture(video_path)
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        frame_skip = max(int(original_fps / 7), 1)
        
        detector = OptimizedDetector(model, device, sequence_length=16)
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            if frame_count % frame_skip == 0:
                results = yolo_pose(frame, verbose=False)
                if len(results[0].keypoints) > 0:
                    kps = results[0].keypoints.xy.cpu().numpy()[0]
                    # Aplica a mesma normalização do treino
                    kps_norm = kps[UPPER_BODY_IDX].copy()
                    nariz = kps_norm[0]
                    ombro_esq, ombro_dir = kps_norm[1], kps_norm[2]
                    
                    pontos_validos = []
                    if nariz[0] > 0 and nariz[1] > 0: pontos_validos.append(nariz)
                    if ombro_esq[0] > 0 and ombro_esq[1] > 0: pontos_validos.append(ombro_esq)
                    if ombro_dir[0] > 0 and ombro_dir[1] > 0: pontos_validos.append(ombro_dir)
                    
                    if len(pontos_validos) > 0:
                        centro = np.mean(pontos_validos, axis=0)
                        kps_norm = kps_norm - centro
                        if ombro_esq[0] > 0 and ombro_dir[0] > 0:
                            escala = np.linalg.norm(ombro_esq - ombro_dir)
                            if escala > 0:
                                kps_norm = kps_norm / escala
                        
                        pred, conf, probs = detector.update(kps_norm)
                        
                        if pred in ["NORMAL", "FURTO"]:
                            records.append({
                                'video': video_file,
                                'frame': frame_count,
                                'true_label': label,
                                'pred_class': pred,
                                'confidence': conf,
                                'prob_normal': probs[0],
                                'prob_furto': probs[1]
                            })
                else:
                    detector.update(np.zeros((7, 2)))
            
            frame_count += 1
        
        cap.release()
    
    return pd.DataFrame(records)

#model, device = load_model()
#
#df_normal = collect_speeds("Dataset/Normal", model, device, label=0)
#df_furto  = collect_speeds("Dataset/Shoplifting", model, device, label=1)
#
#df_all = pd.concat([df_normal, df_furto])
#df_all.to_csv("speeds.csv", index=False)
#
## Inferenciar vídeos para guardar os resultados em csv para saber qual é o threshold médio
#model, device = load_model()
#df_normal = collect_confidences("Dataset/Normal", model, device, label=0)
#df_furto  = collect_confidences("Dataset/Shoplifting", model, device, label=1)
#
#df_all = pd.concat([df_normal, df_furto])
#df_all.to_csv("confidences.csv", index=False)




#import pandas as pd
#import numpy as np
#import matplotlib.pyplot as plt
#
#df = pd.read_csv("speeds.csv")
#
## Separa por classe verdadeira
#df_fp = df[df['true_label'] == 0]  # falsos positivos (normais preditos como furto)
#df_tp = df[df['true_label'] == 1]  # verdadeiros positivos (furtos reais)
#

#print("ESTATÍSTICAS DE VELOCIDADE DO PULSO (wrist_speed)")

#print(f"Falsos Positivos (Normais): média={df_fp['wrist_speed'].mean():.4f}, mediana={df_fp['wrist_speed'].median():.4f}, desvio={df_fp['wrist_speed'].std():.4f}")
#print(f"Verdadeiros Positivos (Furtos): média={df_tp['wrist_speed'].mean():.4f}, mediana={df_tp['wrist_speed'].median():.4f}, desvio={df_tp['wrist_speed'].std():.4f}")
#
## Histograma
#plt.figure(figsize=(10,6))
#plt.hist(df_fp['wrist_speed'], bins=30, alpha=0.7, label='Normais (FP)', color='blue', density=True)
#plt.hist(df_tp['wrist_speed'], bins=30, alpha=0.7, label='Furtos (TP)', color='red', density=True)
#plt.xlabel('Velocidade Média Normalizada do Pulso')
#plt.ylabel('Densidade')
#plt.legend()
#plt.title('Distribuição da Velocidade do Pulso em Predições FURTO')
#plt.grid(alpha=0.3)
#plt.show()
#
## Sugestões de limiar baseadas em percentis dos FP
#print("\nSugestões de limiar (min_wrist_speed):")
#for pct in [75, 80, 85, 90, 95]:
#    th = np.percentile(df_fp['wrist_speed'], pct)
#    tp_above = (df_tp['wrist_speed'] >= th).mean() * 100
#    print(f"  Percentil {pct}% dos FP: {th:.4f} → retém {tp_above:.1f}% dos TP")





import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("speeds.csv")

# Separar por classe verdadeira
df_fp = df[df['true_label'] == 0]  # falsos positivos (normais preditos como furto)
df_tp = df[df['true_label'] == 1]  # verdadeiros positivos (furtos reais)

print("ESTATÍSTICAS DE VELOCIDADE MÁXIMA DO PULSO")
if len(df_fp) > 0:
    print(f"Falsos Positivos (Normais): média={df_fp['wrist_speed'].mean():.4f}, mediana={df_fp['wrist_speed'].median():.4f}, desvio={df_fp['wrist_speed'].std():.4f}")
else:
    print("Falsos Positivos (Normais): sem dados")

print(f"Verdadeiros Positivos (Furtos): média={df_tp['wrist_speed'].mean():.4f}, mediana={df_tp['wrist_speed'].median():.4f}, desvio={df_tp['wrist_speed'].std():.4f}")

# Histograma
plt.figure(figsize=(10,6))
plt.hist(df_fp['wrist_speed'], bins=30, alpha=0.7, label='Normais (FP)', color='blue', density=True)
plt.hist(df_tp['wrist_speed'], bins=30, alpha=0.7, label='Furtos (TP)', color='red', density=True)
plt.xlabel('Velocidade Máxima Normalizada do Pulso')
plt.ylabel('Densidade')
plt.legend()
plt.title('Distribuição da Velocidade Máxima do Pulso em Predições FURTO')
plt.grid(alpha=0.3)
plt.show()

# Sugestões de limiar baseadas em percentis dos FP
print("\nSugestões de limiar (min_wrist_max_speed):")
for pct in [75, 80, 85, 90, 95]:
    th = np.percentile(df_fp['wrist_speed'], pct)
    tp_above = (df_tp['wrist_speed'] >= th).mean() * 100
    print(f"  Percentil {pct}% dos FP: {th:.4f} → retém {tp_above:.1f}% dos TP")
















# ============================================================
# CLASSIFICADOR SIMPLES (sem optimizações)
# ============================================================
class SimpleTorsoClassifier:
    def __init__(self, model, device, sequence_length=16):
        self.model = model
        self.device = device
        self.sequence_length = sequence_length
        self.pose_buffer = deque(maxlen=sequence_length)
        self.UPPER_BODY_IDX = [0, 5, 6, 7, 8, 9, 10, 11, 12]  # 9 pontos
        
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
    
    def update(self, kps_raw):
        kps_norm = self.normalize_pose(kps_raw)
        self.pose_buffer.append(kps_norm)
        
        if len(self.pose_buffer) < self.sequence_length:
            return "COLETANDO", 0.0, [0.5, 0.5]
        
        kps_array = np.array(list(self.pose_buffer))  # (16, 9, 2)
        
        # Velocidade
        vel_array = np.zeros_like(kps_array)
        vel_array[1:] = kps_array[1:] - kps_array[:-1]
        vel_array[0] = vel_array[1]
        
        # Achatar
        kps_flat = kps_array.reshape(16, 18)
        vel_flat = vel_array.reshape(16, 18)
        combined = np.concatenate([kps_flat, vel_flat], axis=-1)  # (16, 36)
        
        input_tensor = torch.tensor(combined, dtype=torch.float32).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            output = self.model(input_tensor)
            prob = torch.softmax(output, dim=1)
            pred = output.argmax(1).item()
            conf = prob[0][pred].item()
            probs = prob[0].cpu().numpy()
        
        pred_class = "FURTO" if pred == 1 else "NORMAL"
        return pred_class, conf, probs
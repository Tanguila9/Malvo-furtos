import cv2
import numpy as np
from ultralytics import YOLO
from optimizer import OptimizedDetector
from load_model import load_model
from emitter import action

saved_kps = []

def predict_video(video_path, model, device):
    yolo_pose = YOLO("yolov8s-pose.pt")
    UPPER_BODY_IDX = [0, 5, 6, 7, 8, 9, 10, 11, 12]

    SKELETON_CONNECTIONS = [
        (0, 1), (0, 2),   # Nariz -> Ombros
        (1, 3), (2, 4),   # Ombros -> Cotovelos
        (3, 5), (4, 6),   # Cotovelos -> Pulsos
        (1, 7), (2, 8),   # Ombros -> Quadris
        (7, 8)            # Quadril esq -> Quadril dir
    ]

    COLOR_NORMAL = (0, 255, 0)
    COLOR_FURTO = (0, 0, 255)
    COLOR_SKELETON = (255, 255, 0)
    COLOR_NO_PERSON = (200, 200, 200)
    COLOR_COLETANDO = (255, 255, 0)

    cap = cv2.VideoCapture(video_path)
    original_fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frame_skip = max(int(original_fps / 7), 1)
    detector = OptimizedDetector(model, device)

    frame_count = 0
    current_pred = "AGUARDANDO..."
    current_conf = 0.0
    current_probs = [0.5, 0.5]
    paused = False

    print(f"\nAnalisando: {video_path}")
    print(f"FPS Original: {original_fps:.1f} | Amostrando a 7 FPS")
    print("\nCONTROLES: ESPAÇO (pausar) | Q (sair) | R (reset)")
    print("Coletando 16 frames...")
    last_kps_display = None

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                frame_count = 0
                detector = OptimizedDetector(model, device)
                continue

            if frame_count % frame_skip == 0:
                results = yolo_pose(frame, verbose=False)

                if len(results[0].keypoints) > 0:
                    kps = results[0].keypoints.xy.cpu().numpy()[0]
                    kps_display = kps.copy()
                    saved_kps.append(kps.copy())
                    current_pred, current_conf, current_probs = detector.update(kps)
                else:
                    kps_display = None
                    current_pred, current_conf, current_probs = detector.update(np.zeros((17, 2)))

                if 'kps_display' in locals() and kps_display is not None:
                    last_kps_display = kps_display
                else:
                    last_kps_display = None

            # Desenhar esqueleto
            if 'last_kps_display' in locals() and last_kps_display is not None:
                for idx in UPPER_BODY_IDX:
                    x, y = last_kps_display[idx]
                    if x > 0 and y > 0:
                        cv2.circle(frame, (int(x), int(y)), 5, COLOR_SKELETON, -1)

                for connection in SKELETON_CONNECTIONS:
                    idx1, idx2 = connection
                    if idx1 < len(UPPER_BODY_IDX) and idx2 < len(UPPER_BODY_IDX):
                        x1, y1 = last_kps_display[UPPER_BODY_IDX[idx1]]
                        x2, y2 = last_kps_display[UPPER_BODY_IDX[idx2]]
                        if x1 > 0 and y1 > 0 and x2 > 0 and y2 > 0:
                            cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), COLOR_SKELETON, 2)

        # Interface
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (width, 150), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

        cv2.putText(frame, "DETECCAO DE FURTOS - Inteligencia artificial", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        buffer_len = len(detector.pose_buffer)

        if current_pred == "SEM_PESSOA":
            status_text = "NENHUMA PESSOA DETECTADA"
            status_color = COLOR_NO_PERSON
        elif current_pred in ["COLETANDO", "PROCESSANDO"]:
            status_text = f"{current_pred}... ({buffer_len}/16)"
            status_color = COLOR_COLETANDO
        else:
            status_text = f"Classificacao: {current_pred}"
            status_color = COLOR_FURTO if current_pred == "FURTO" else COLOR_NORMAL
            status_action = 1 if current_pred == "FURTO" else 0

            if status_action == 1:
                action(status_action)

        cv2.putText(frame, status_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)

        if current_pred not in ["COLETANDO", "AGUARDANDO...", "PROCESSANDO"]:
            conf_text = f"Confianca: {current_conf:.1%}"
            cv2.putText(frame, conf_text, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            bar_width = 200
            cv2.rectangle(frame, (10, 100), (10 + bar_width, 115), (100, 100, 100), -1)
            fill_width = int(bar_width * current_conf)
            cv2.rectangle(frame, (10, 100), (10 + fill_width, 115), status_color, -1)
            cv2.rectangle(frame, (10, 100), (10 + bar_width, 115), (255, 255, 255), 2)

            prob_text = f"Normal: {current_probs[0]:.1%} | Furto: {current_probs[1]:.1%}"
            cv2.putText(frame, prob_text, (220, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        buffer_text = f"Buffer: {buffer_len}/16 | LT: {len(detector.long_term_buffer)}/48"
        cv2.putText(frame, buffer_text, (width - 350, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)

        if paused:
            cv2.putText(frame, "PAUSADO", (width//2 - 60, height//2), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)

        cv2.imshow("Analise de Furtos - Optimized Torso", frame)

        key = cv2.waitKey(30) & 0xFF
        if key == ord('q') or key == 27:
            break
        elif key == ord(' '):
            paused = not paused
        elif key == ord('r'):
            detector = OptimizedDetector(model, device)
            print("Detector resetado!")

        if not paused:
            frame_count += 1
    np.save("video.npy", np.array(saved_kps))

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nAnalise concluida! Ultima: {current_pred} ({current_conf:.1%})")

# ============================================================
# EXECUTAR
# ============================================================
if __name__ == "__main__":
    model, device = load_model()
    video_teste = "Lojas_Dataset/Normal/Normal (2).mp4"
    predict_video(video_teste, model, device)

'''
Lojas_Dataset/Normal/Normal (2).mp4  pegou e voltou
Lojas_Dataset/Normal/Normal (7).mp4
Lojas_Dataset/Furto/Furto (3).mp4
Lojas_Dataset/Furto/Furto (10).mp4
'''
import subprocess
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from lstm_model import PoseLSTMWithTorso
from optimizer import OptimizedDetector
from emitter import action
import time

# ============================================================
# CONFIGURAÇÃO
# ============================================================
RTSP_URL        = 'rtsp://admin:12345678deo@192.168.138.4:554/onvif1'
FPS_TARGET      = 7
SEQUENCE_LENGTH = 16
WIDTH, HEIGHT   = 640, 360

UPPER_BODY_IDX = [0, 5, 6, 7, 8, 9, 10, 11, 12]
SKELETON_CONNECTIONS = [
    (0, 1), (0, 2),
    (1, 3), (2, 4),
    (3, 5), (4, 6),
    (1, 7), (2, 8),
    (7, 8)
]

COLOR_NORMAL    = (0, 255, 0)
COLOR_FURTO     = (0, 0, 255)
COLOR_SKELETON  = (255, 255, 0)
COLOR_NO_PERSON = (200, 200, 200)
COLOR_COLETANDO = (255, 255, 0)


# ============================================================
# VISUALIZAÇÃO
# ============================================================
def draw_skeleton(frame, kps_raw):
    for idx in UPPER_BODY_IDX:
        x, y = kps_raw[idx]
        if x > 0 and y > 0:
            cv2.circle(frame, (int(x), int(y)), 5, COLOR_SKELETON, -1)
    for idx1, idx2 in SKELETON_CONNECTIONS:
        if idx1 < len(UPPER_BODY_IDX) and idx2 < len(UPPER_BODY_IDX):
            x1, y1 = kps_raw[UPPER_BODY_IDX[idx1]]
            x2, y2 = kps_raw[UPPER_BODY_IDX[idx2]]
            if x1 > 0 and y1 > 0 and x2 > 0 and y2 > 0:
                cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), COLOR_SKELETON, 2)


def draw_overlay(frame, current_pred, current_conf, current_probs, buffer_len, lt_buffer_len, width, height):
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, 150), (0, 0, 0), -1)
    frame[:] = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

    cv2.putText(frame, "DETECCAO DE FURTOS - Inteligencia Artificial",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    buffer_len_val = buffer_len

    if current_pred == "SEM_PESSOA":
        status_text  = "NENHUMA PESSOA DETECTADA"
        status_color = COLOR_NO_PERSON
    elif current_pred in ["COLETANDO", "PROCESSANDO"]:
        status_text  = f"{current_pred}... ({buffer_len_val}/16)"
        status_color = COLOR_COLETANDO
    else:
        status_text  = f"Classificacao: {current_pred}"
        status_color = COLOR_FURTO if current_pred == "FURTO" else COLOR_NORMAL
        #status_action = 1 if current_pred == "FURTO" else 0

#        if status_action == 1:
#            action(status_action)


    cv2.putText(frame, status_text, (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)

    #if current_pred not in ["COLETANDO", "AGUARDANDO...", "PROCESSANDO"]:
    #    conf_text = f"Confianca: {current_conf:.1%}"
    #    cv2.putText(frame, conf_text, (10, 90),
    #                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    #
    #    bar_width  = 200
    #    fill_width = int(bar_width * current_conf)
    #    cv2.rectangle(frame, (10, 100), (10 + bar_width, 115), (100, 100, 100), -1)
    #    cv2.rectangle(frame, (10, 100), (10 + fill_width, 115), status_color, -1)
    #    cv2.rectangle(frame, (10, 100), (10 + bar_width, 115), (255, 255, 255), 2)
    #
    #    prob_text = f"Normal: {current_probs[0]:.1%} | Furto: {current_probs[1]:.1%}"
    #    cv2.putText(frame, prob_text, (220, 112),
    #                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    buffer_text = f"Buffer: {buffer_len_val}/16 | LT: {lt_buffer_len}/48"
    cv2.putText(frame, buffer_text, (width - 350, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)

    if current_pred == "FURTO":
        cv2.rectangle(frame, (0, 0), (width, height), COLOR_FURTO, 5)


# ============================================================
# MAIN
# ============================================================
def main():
    device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pose_model = YOLO("yolov8s-pose.pt")  # mesmo modelo do código de vídeo

    # Warm-up
    dummy = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    for _ in range(10):
        pose_model(dummy, verbose=False)
    print("YOLO aquecido!")

    model = PoseLSTMWithTorso(
        input_size=36,
        hidden_size=128,
        num_layers=2,
        num_classes=2,
        dropout=0.5
    )
    checkpoint = torch.load("models/malvo-1.0.pth", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint)
    model = model.to(device)
    model.eval()
    print(f"Modelo LSTM carregado em {device}!")

    detector = OptimizedDetector(model, device, sequence_length=SEQUENCE_LENGTH)

    cmd = [
        'ffmpeg',
        '-fflags', 'nobuffer',
        '-flags', 'low_delay',
        '-i', RTSP_URL,
        '-vf', f'fps={FPS_TARGET},scale={WIDTH}:{HEIGHT}',
        '-f', 'image2pipe',
        '-pix_fmt', 'bgr24',
        '-vcodec', 'rawvideo', '-'
    ]
    pipe = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=10**8
    )

    frame_size  = WIDTH * HEIGHT * 3

    current_pred     = "AGUARDANDO..."
    current_conf     = 0.0
    current_probs    = [0.5, 0.5]
    last_kps_display = None

    print(f"FPS captura: {FPS_TARGET} | Amostrando a {FPS_TARGET} FPS")
    print("CONTROLOS: Q (sair) | R (reset detector)")

    frame_id = 0

    while True:
        try:

            raw = pipe.stdout.read(frame_size)
            print(f"RAW {len(raw)} | Frame_Size {frame_size}")
            if len(raw) != frame_size:
                break

            frame = np.frombuffer(raw, dtype=np.uint8).reshape((HEIGHT, WIDTH, 3)).copy()
            print(f"frame ID: {frame_id}")
            print(f"tempo: {time.time():.3f}")

            cv2.putText(
                frame,
                f"tempo: {time.time():.3f}",
                (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2
            )

            frame_id += 1

            results = pose_model(frame, verbose=False)

            if len(results[0].keypoints) > 0:
                kps = results[0].keypoints.xy.cpu().numpy()[0]
                last_kps_display = kps.copy()
                current_pred, current_conf, current_probs = detector.update(kps)
            else:
                last_kps_display = None
                current_pred, current_conf, current_probs = detector.update(np.zeros((17, 2)))

            if last_kps_display is not None:
                draw_skeleton(frame, last_kps_display)

            draw_overlay(frame, current_pred, current_conf, current_probs,
                        len(detector.pose_buffer), len(detector.long_term_buffer),
                        WIDTH, HEIGHT)

            cv2.imshow("Malvo Detecao de Furtos (RTSP)", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
            elif key == ord('r'):
                detector = OptimizedDetector(model, device, sequence_length=SEQUENCE_LENGTH)
                print("Detector resetado!")
        except Exception as e:
            print(e)

    pipe.wait()
    print(pipe.stderr.read())
    pipe.terminate()
    cv2.destroyAllWindows()
    print(f"Concluído! Última classificação: {current_pred} ({current_conf:.1%})")


if __name__ == "__main__":
    main()
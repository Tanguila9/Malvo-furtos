import cv2
import time

RTSP_URL = 'rtsp://admin:12345678deo@192.168.94.4:554/onvif1'
WIDTH, HEIGHT   = 640, 360

def conn():
    cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)

    cap.set(cv2.CAP_PROP_BUFFERSIZE,2)

    return cap

while True:
    print("Conectando...")

    cap = conn()

    if not cap.isOpened():
        print("Falha na conexão. Tentando conectar em 10 segundos")
        time.sleep(10)
        continue

    print("Conectado!")
    while True:
        ret, frame = cap.read()

        if not ret:
            print("Perda de conexão. Reconectando")
            break

        img = cv2.resize(frame,(WIDTH,HEIGHT))

        cv2.imshow("Câmera", img)

        if cv2.waitKey(1) == 27:
            cap.release()
            cv2.destroyAllWindows()
            exit()
        
    cap.release()
    time.sleep(2)
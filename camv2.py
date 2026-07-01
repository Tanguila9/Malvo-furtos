import av
import cv2
import time
import threading

URL = "rtsp://admin:12345678deo@192.168.94.4:554/onvif1"

new_width = 600
new_height = 500

def open_container_with_timeout(url, timeout=10):
    """Abre o container em thread separada com timeout"""
    result = [None, None]
    
    def _open():
        try:
            result[0] = av.open(
                url,
                options={
                    "rtsp_transport": "udp",  # TCP é mais estável que UDP
                    "stimeout": "5000000",
                    "fflags": "nobuffer",
                    "flags": "low_delay",
                    "max_delay": "500000",
                }
            )
        except Exception as e:
            result[1] = e
    
    t = threading.Thread(target=_open)
    t.daemon = True
    t.start()
    t.join(timeout=timeout)
    
    if t.is_alive():
        raise TimeoutError("Timeout ao conectar no RTSP")
    if result[1]:
        raise result[1]
    return result[0]

def stream():
    while True:
        container = None
        try:
            print("Conectando...")
            container = open_container_with_timeout(URL, timeout=10)
            print("Conectado!")

            for frame in container.decode(video=0):
                img = frame.to_ndarray(format="bgr24")
                img = cv2.resize(img, (new_width, new_height))
                cv2.imshow("Stream", img)

                if cv2.waitKey(1) == 27:
                    cv2.destroyAllWindows()
                    return

        except TimeoutError as e:
            print(f"Timeout: {e}, reconectando em 10s...")
            time.sleep(10)

        except Exception as e:
            print(f"Erro no stream: {e}, reconectando em 10s...")
            time.sleep(10)

        finally:
            if container:
                try:
                    container.close()
                except:
                    pass

stream()
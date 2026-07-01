import av
import cv2
import time

URL = "rtsp://admin:12345678deo@192.168.94.4:554/onvif1"

# Define new width and height
new_width = 600
new_height = 500

def stream():
    while True:
        try:
            print("Conectando...")
            container = av.open(
                URL,
                options={
                    "rtsp_transport": "udp",
                    "stimeout": "5000000",
                    "fflags": "nobuffer",
                }
            )

            for frame in container.decode(video=0):
                img = frame.to_ndarray(format="bgr24")
                img = cv2.resize(img, (new_width, new_height))

                
                cv2.imshow("Stream", img)


                if cv2.waitKey(1) == 27:
                    cv2.destroyAllWindows()
                    return
            

        except Exception as e:
            print("Erro no stream, reconectando em 10s...", e)
            try:
                container.close()
            except:
                pass
            time.sleep(10)

stream()
import requests

def action(furto):
    IP_ESP32 = "192.168.217.58"

    try:

        if furto == 1:
            requests.get(f"http://{IP_ESP32}/furto/on", timeout=10)
            return True
        else:
            return False
    except Exception:
        print("Erro de conexão!")
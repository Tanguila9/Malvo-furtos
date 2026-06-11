from lstm_model import PoseLSTMWithTorso
import torch

# ============================================================
# CARREGAR MODELO
# ============================================================
def load_model():
    model = PoseLSTMWithTorso(
        input_size=36,
        hidden_size=128,
        num_layers=2,
        num_classes=2,
        dropout=0.5
    )
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    checkpoint = torch.load(
        "models/malvo-1.0.pth",   # ficheiro correto
        map_location=device,
        weights_only=True
    )
    
    model.load_state_dict(checkpoint)
    model = model.to(device)
    model.eval()
    
    print(f"Modelo com Tronco (H128, 83.3% acc) carregado!")
    return model, device
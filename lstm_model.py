import torch.nn as nn
import torch.nn.functional as F

#============================
# MODELO SEM PERNAS E SEM TRONCO
class PoseLSTMWithMotion(nn.Module):
    def __init__(self, input_size=28, hidden_size=128, num_layers=2, num_classes=2, dropout=0.5):
        super().__init__()
        
        self.embedding = nn.Linear(input_size, hidden_size)
        
        self.lstm = nn.LSTM(
            input_size=hidden_size, 
            hidden_size=hidden_size, 
            num_layers=num_layers, 
            batch_first=True,
            bidirectional=True,
            dropout=dropout
        )
        
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_size * 2,  # 256
            num_heads=4,
            dropout=dropout,
            batch_first=True
        )
        
        self.layer_norm = nn.LayerNorm(hidden_size * 2)  # 256
        
        # Classificador EXATO do checkpoint
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),  # 256 → 64
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)       # 64 → 2
        )
        
    def forward(self, x):
        x = self.embedding(x)                    # (B, 16, 28) → (B, 16, 128)
        lstm_out, _ = self.lstm(x)               # (B, 16, 256)
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        out = self.layer_norm(lstm_out + attn_out)
        out = out.mean(dim=1)                    # (B, 256)
        out = self.classifier(out)               # (B, 2)
        return out


#========================
# MODELO COM TRONCO
class PoseLSTMWithTorso(nn.Module):
    def __init__(self, input_size=36, hidden_size=128, num_layers=2, num_classes=2, dropout=0.5):
        super().__init__()
        self.embedding = nn.Linear(input_size, hidden_size)
        self.lstm = nn.LSTM(hidden_size, hidden_size, num_layers, batch_first=True, bidirectional=True, dropout=dropout)
        self.attention = nn.MultiheadAttention(hidden_size*2, num_heads=4, dropout=dropout, batch_first=True)
        self.layer_norm = nn.LayerNorm(hidden_size*2)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size*2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )
        
    def forward(self, x):
        x = self.embedding(x)
        lstm_out, _ = self.lstm(x)
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        out = self.layer_norm(lstm_out + attn_out)
        out = out.mean(dim=1)
        return self.classifier(out)
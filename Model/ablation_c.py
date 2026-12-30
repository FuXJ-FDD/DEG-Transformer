import math, torch, torch.nn as nn, torch.nn.functional as F

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        d = x.size(-1)
        return x * math.sqrt(d) + self.pe[:x.size(1), :]

class TransformerLayer(nn.Module):
    def __init__(self, d_model, nhead, dff, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dff)
        self.linear2 = nn.Linear(dff, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        attn_out, _ = self.self_attn(x, x, x)
        x = self.norm1(x + self.dropout(attn_out))
        ff = self.linear2(F.relu(self.linear1(x)))
        x = self.norm2(x + self.dropout(ff))
        return x

def temporal_difference(x):
    diff = x[:, 1:, :] - x[:, :-1, :]
    return torch.cat([torch.zeros_like(x[:, :1, :]), diff], dim=1)

class Ablation_C(nn.Module):
    def __init__(self, in_channels=10, d_model=128, nhead=4, dff=256, num_layers=2,
                 num_classes=4, seq_len=15, dropout=0.1):
        super().__init__()
        self.main_proj = nn.Linear(in_channels, d_model)
        self.diff_proj = nn.Linear(in_channels, d_model)
        self.fusion = nn.Linear(d_model * 2, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        self.dropout_layer = nn.Dropout(dropout)
        self.layers = nn.ModuleList([TransformerLayer(d_model, nhead, dff, dropout) for _ in range(num_layers)])
        self.output_proj = nn.Linear(d_model, num_classes)

    def forward(self, x):
        xt = x.transpose(1, 2)
        main = self.main_proj(xt)
        diff = self.diff_proj(temporal_difference(xt))
        fused = self.fusion(torch.cat([main, diff], dim=-1))
        fused = self.pos_encoder(fused)
        fused = self.dropout_layer(fused)
        for layer in self.layers:
            fused = layer(fused)
        return self.output_proj(fused).transpose(1, 2)

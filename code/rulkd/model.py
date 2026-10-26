"""Transformer encoder for RUL regression at five sizes (training-protocol.md, section 4)."""
import torch
import torch.nn as nn

N_SENSORS = 14
WINDOW = 30

# name: (d, L, h)
SIZES = {"T": (64, 3, 4), "A": (32, 2, 4), "B": (16, 2, 2), "C": (16, 1, 2), "D": (8, 1, 2)}
EXPECTED_PARAMS = {"T": 103489, "A": 18625, "B": 5217, "C": 2993, "D": 985}
EXPECTED_MACS = {"T": 3321664, "A": 620192, "B": 187216, "C": 96976, "D": 33128}


class Block(nn.Module):
    def __init__(self, d, h, p):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, h, dropout=0.0, batch_first=True)
        self.norm2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 2 * d)
        self.fc2 = nn.Linear(2 * d, d)
        self.act = nn.GELU()
        self.drop = nn.Dropout(p)

    def forward(self, x, need_attn=False):
        z = self.norm1(x)
        a, w = self.attn(z, z, z, need_weights=need_attn, average_attn_weights=True)
        x = x + self.drop(a)
        z = self.norm2(x)
        x = x + self.drop(self.fc2(self.drop(self.act(self.fc1(z)))))
        return x, w


class RULTransformer(nn.Module):
    def __init__(self, d, n_layers, n_heads, dropout=0.0, window=WINDOW, n_inputs=N_SENSORS):
        super().__init__()
        self.proj = nn.Linear(n_inputs, d)
        self.pos = nn.Parameter(torch.empty(1, window, d).normal_(0.0, 0.02))
        self.blocks = nn.ModuleList([Block(d, n_heads, dropout) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)

    def forward(self, x, return_attn=False):
        """Returns the scaled RUL (batch,). With return_attn, also the head-averaged
        attention of the last block (batch, 30, 30)."""
        x = self.proj(x) + self.pos
        w = None
        last = len(self.blocks) - 1
        for i, block in enumerate(self.blocks):
            x, w_i = block(x, need_attn=return_attn and i == last)
            if i == last:
                w = w_i
        y = self.head(self.norm(x).mean(dim=1)).squeeze(-1)
        return (y, w) if return_attn else y


class SensorTransformer(nn.Module):
    """Section 18.2: the same encoder with the window transposed, so attention runs over the 14 sensors.
    Token i is sensor i's `window` readings, projected to width d; learned positional embedding per sensor."""

    def __init__(self, d, n_layers, n_heads, dropout=0.0, window=WINDOW):
        super().__init__()
        self.proj = nn.Linear(window, d)
        self.pos = nn.Parameter(torch.empty(1, N_SENSORS, d).normal_(0.0, 0.02))
        self.blocks = nn.ModuleList([Block(d, n_heads, dropout) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)

    def forward(self, x, return_attn=False):
        """x: (batch, window, 14). With return_attn, also the last block's attention (batch, 14, 14)."""
        x = self.proj(x.transpose(1, 2)) + self.pos
        w = None
        last = len(self.blocks) - 1
        for i, block in enumerate(self.blocks):
            x, w_i = block(x, need_attn=return_attn and i == last)
            if i == last:
                w = w_i
        y = self.head(self.norm(x).mean(dim=1)).squeeze(-1)
        return (y, w) if return_attn else y


class RULLSTM(nn.Module):
    """Section 18.2: LSTM over the window; last step's hidden state -> dropout -> linear output."""

    def __init__(self, hidden, n_layers, dropout=0.0):
        super().__init__()
        self.lstm = nn.LSTM(N_SENSORS, hidden, num_layers=n_layers, batch_first=True,
                            dropout=dropout if n_layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x, return_attn=False):
        assert not return_attn, "an LSTM has no attention map"
        out, _ = self.lstm(x)
        return self.head(self.drop(out[:, -1])).squeeze(-1)


# Amendment B (section 18.2): sensor-attention Transformers at the sizes of T, A, D; LSTMs at matched sizes
SENSOR_SIZES = {"ST": "T", "SA": "A", "SD": "D"}
LSTM_SIZES = {"LL": (88, 2), "LM": (60, 1), "LS": (10, 1)}  # name: (hidden, layers)
ALL_MODELS = list(SIZES) + list(SENSOR_SIZES) + list(LSTM_SIZES)
# section 18.2 table, keyed by (model, window)
EXPECTED_PARAMS_B = {("T", 60): 105409, ("A", 60): 19585, ("D", 60): 1225,
                     ("ST", 30): 103489, ("SA", 30): 18625, ("SD", 30): 985,
                     ("ST", 60): 105409, ("SA", 60): 19585, ("SD", 60): 1225,
                     ("LL", 30): 99353, ("LM", 30): 18301, ("LS", 30): 1051,
                     ("LL", 60): 99353, ("LM", 60): 18301, ("LS", 60): 1051}


def family(name):
    if name in SIZES:
        return "time_transformer"
    if name in SENSOR_SIZES:
        return "sensor_transformer"
    if name in LSTM_SIZES:
        return "lstm"
    raise KeyError(name)


def build(name, dropout=0.0, window=WINDOW, n_inputs=N_SENSORS):
    """n_inputs (section 21: 15 with the cycle number) is supported for the time-attention Transformers only."""
    fam = family(name)
    if n_inputs != N_SENSORS:
        assert fam == "time_transformer", "n_inputs is only supported for the time-attention Transformers"
        d, n_layers, n_heads = SIZES[name]
        return RULTransformer(d, n_layers, n_heads, dropout, window, n_inputs)
    if fam == "lstm":
        hidden, n_layers = LSTM_SIZES[name]
        return RULLSTM(hidden, n_layers, dropout)
    d, n_layers, n_heads = SIZES[SENSOR_SIZES.get(name, name)]
    cls = SensorTransformer if fam == "sensor_transformer" else RULTransformer
    return cls(d, n_layers, n_heads, dropout, window)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def macs(name, t=WINDOW):
    """Multiply-accumulates of one forward pass of one window of length t (sections 10 and 18.4).
    Matrix products only; normalisation, activations, softmax, gate nonlinearities and biases are not counted."""
    fam = family(name)
    if fam == "lstm":
        hidden, n_layers = LSTM_SIZES[name]
        per_step = sum(4 * hidden * ((N_SENSORS if i == 0 else hidden) + hidden) for i in range(n_layers))
        return t * per_step + hidden
    d, n_layers, _ = SIZES[SENSOR_SIZES.get(name, name)]
    if fam == "sensor_transformer":
        n = N_SENSORS  # tokens; each token's input is t readings
        return n * t * d + n_layers * (8 * n * d * d + 2 * n * n * d) + d
    return N_SENSORS * t * d + n_layers * (8 * t * d * d + 2 * t * t * d) + d

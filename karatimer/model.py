import math
import os
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from transformers import HubertConfig, HubertModel, Wav2Vec2Config, Wav2Vec2Model

SAMPLE_RATE = 16_000
WEIGHTS_URL = "https://github.com/Jerry-at-GH/karatimer/releases/download/v2.0/karatimer.safetensors"
WEIGHTS_SHA256 = "8b1eed1477ecdb143af648e4d1e4377142180d547910d50f23e311a3658e956c"
MODEL_DIR = Path(os.environ.get(
    "KARATIMER_MODEL_DIR",
    Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "karatimer",
)).expanduser()

WIDTH = 1024
HEADS = 8
POSITIONS = 5000


class Head(nn.Module):
    """two convolutions and a two-layer bidirectional gru over frames."""

    def __init__(self, width, channels, hidden, outputs):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(width, channels, 5, padding=2), nn.GroupNorm(8, channels), nn.SiLU(),
            nn.Conv1d(channels, channels, 3, padding=1), nn.GroupNorm(8, channels), nn.SiLU(),
        )
        self.gru = nn.GRU(channels, hidden, num_layers=2, batch_first=True, bidirectional=True)
        self.output = nn.Linear(2 * hidden, outputs)

    def forward(self, x):
        # x is (batch, channels, frames)
        return self.output(self.gru(self.layers(x).transpose(1, 2))[0])


def voice_head(width):
    # sung, (unused), ending
    return Head(width, 192, 128, 3)


def english_head(width):
    # blank and 39 english phonemes
    return Head(width, 256, 192, 40)


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.expand = nn.Linear(WIDTH, 4 * WIDTH, bias=False)
        self.project = nn.Linear(4 * WIDTH, WIDTH, bias=False)

    def forward(self, x):
        return self.project(F.silu(self.expand(self.norm(x))))


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.query = nn.Linear(WIDTH, WIDTH, bias=False)
        self.key = nn.Linear(WIDTH, WIDTH, bias=False)
        self.value = nn.Linear(WIDTH, WIDTH, bias=False)
        self.output = nn.Linear(WIDTH, WIDTH, bias=False)
        self.position = nn.Linear(WIDTH, WIDTH, bias=False)
        self.content_bias = nn.Parameter(torch.empty(HEADS, WIDTH // HEADS))
        self.position_bias = nn.Parameter(torch.empty(HEADS, WIDTH // HEADS))

    def forward(self, x, positions, masked):
        batch = x.size(0)
        query = self.query(x).view(batch, -1, HEADS, WIDTH // HEADS)
        key = self.key(x).view(batch, -1, HEADS, WIDTH // HEADS).transpose(1, 2)
        value = self.value(x).view(batch, -1, HEADS, WIDTH // HEADS).transpose(1, 2)
        position = self.position(positions).view(positions.size(0), -1, HEADS, WIDTH // HEADS).transpose(1, 2)
        relative = (query + self.position_bias).transpose(1, 2) @ position.transpose(-2, -1)
        frames, length = relative.shape[2], relative.shape[3]
        relative = F.pad(relative, pad=(1, 0)).view(batch, HEADS, -1, frames)[:, :, 1:].view(batch, HEADS, frames, length)
        content = (query + self.content_bias).transpose(1, 2) @ key.transpose(2, 3)
        scores = (content + relative[..., :content.size(-1)]) / math.sqrt(WIDTH // HEADS)
        weights = F.softmax(scores.masked_fill(masked, -10000.0), dim=-1, dtype=torch.float32).masked_fill(masked, 0.0)
        x = torch.matmul(weights.to(query.dtype), value)
        return self.output(x.transpose(1, 2).reshape(batch, -1, WIDTH).contiguous())


class Convolution(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.expand = nn.Conv1d(WIDTH, 2 * WIDTH, 1, bias=False)
        self.depthwise = nn.Conv1d(WIDTH, WIDTH, 9, padding=4, groups=WIDTH, bias=False)
        self.depthwise_norm = nn.LayerNorm(WIDTH)
        self.project = nn.Conv1d(WIDTH, WIDTH, 1, bias=False)

    def forward(self, x, padded):
        x = F.glu(self.expand(x.transpose(1, 2)), dim=1).masked_fill(padded, 0.0)
        x = self.depthwise_norm(self.depthwise(x).transpose(1, 2)).transpose(1, 2)
        return self.project(F.silu(x)).transpose(1, 2)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.before = FeedForward()
        self.attention = Attention()
        self.convolution = Convolution()
        self.after = FeedForward()
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, x, positions, masked, padded):
        x = x + 0.5 * self.before(x)
        x = x + self.attention(self.attention.norm(x), positions, masked)
        x = x + self.convolution(self.convolution.norm(x), padded)
        x = x + 0.5 * self.after(x)
        return self.norm(x)


def relative_positions():
    offsets = torch.arange(POSITIONS - 1, -POSITIONS, -1, dtype=torch.float32).unsqueeze(1)
    table = torch.zeros(2 * POSITIONS - 1, WIDTH)
    rates = torch.exp(torch.arange(0, WIDTH, 2, dtype=torch.float32) * -(math.log(10000.0) / WIDTH))
    table[:, 0::2] = torch.sin(offsets * rates)
    table[:, 1::2] = torch.cos(offsets * rates)
    return table.unsqueeze(0)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.subsample = nn.Sequential(
            nn.Conv2d(1, 256, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(256, 256, 3, 2, 1, groups=256), nn.Conv2d(256, 256, 1), nn.ReLU(),
            nn.Conv2d(256, 256, 3, 2, 1, groups=256), nn.Conv2d(256, 256, 1), nn.ReLU(),
        )
        self.project = nn.Linear(2560, WIDTH)
        self.blocks = nn.ModuleList(Block() for _ in range(24))

    def forward(self, features, valid):
        x = features.masked_fill(~valid.unsqueeze(-1).bool(), 0.0).unsqueeze(1)
        x = self.subsample(x)
        batch, channels, frames, bins = x.shape
        x = self.project(x.transpose(1, 2).reshape(batch, frames, channels * bins))
        center = self.positions.size(1) // 2 + 1
        positions = self.positions[:, center - frames:center + frames - 1].to(dtype=x.dtype).expand(batch, -1, -1)
        lengths = valid.sum(-1).to(dtype=torch.int)
        for _ in range(3):
            lengths = torch.div(lengths + 2 - 3, 2, rounding_mode="floor") + 1
        keep = torch.arange(frames, device=valid.device) < lengths.clamp_min(0).to(dtype=torch.int)[:, None]
        keep = keep.unsqueeze(1).expand(-1, frames, -1)
        keep = (keep & keep.transpose(1, 2)).unsqueeze(1)
        masked = keep.squeeze(1).logical_not()[:, :, :frames].unsqueeze(1)
        padded = torch.all(~keep, dim=-1)
        for block in self.blocks:
            x = block(x, positions, masked, padded)
        return x


class MainReader(nn.Module):
    """reads kana, english phonemes, vowels and singing from log-mel features."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mel", torch.empty(80, 257))
        self.encoder = Encoder()
        self.upsample = nn.Sequential(nn.Conv1d(WIDTH, 256, 3, padding=1), nn.GroupNorm(8, 256), nn.GELU())
        self.kana = nn.Linear(256, 83)
        self.english = english_head(256)
        self.voice = voice_head(259)
        self.vowel = nn.Linear(256, 8)

    def features(self, clips, device):
        lengths = [len(clip) for clip in clips]
        audio = np.zeros((len(clips), max(lengths)), dtype=np.float32)
        for index, clip in enumerate(clips):
            audio[index, :len(clip)] = clip
        audio = torch.from_numpy(audio).to(device)
        lengths = torch.tensor(lengths).to(device)
        audio = audio.masked_fill(~(torch.arange(audio.shape[1], device=device).unsqueeze(0) < lengths.unsqueeze(1)), 0.0)
        audio = torch.cat([audio[:, :1], audio[:, 1:] - 0.97 * audio[:, :-1]], dim=1)
        window = torch.hann_window(400, periodic=False).to(dtype=torch.float, device=device)
        spectrum = torch.stft(audio, 512, hop_length=160, win_length=400, center=True, window=window,
                              return_complex=True, pad_mode="constant")
        power = torch.sqrt(torch.view_as_real(spectrum).pow(2).sum(-1)).pow(2.0)
        x = torch.log(self.mel @ power + 2**-24).permute(0, 2, 1)
        lengths = torch.floor_divide(lengths + 512 - 512, 160)
        # per-band mean and deviation over the valid frames
        x = x.transpose(1, 2)
        valid = torch.arange(x.shape[2], device=device).unsqueeze(0) < lengths.unsqueeze(1)
        count = valid.sum(dim=1).clamp_min(1)
        mean = torch.where(valid.unsqueeze(1), x, 0.0).sum(dim=2) / count.unsqueeze(1)
        deviation = torch.sqrt(
            torch.sum(torch.where(valid.unsqueeze(1), x - mean.unsqueeze(2), 0.0) ** 2, dim=2)
            / (count - 1).clamp_min(1).unsqueeze(1)
        ) + 1e-5
        x = ((x - mean.unsqueeze(2)) / deviation.unsqueeze(2)).transpose(1, 2)
        x = x * (torch.arange(x.shape[1], device=device)[None, :] < lengths[:, None]).unsqueeze(-1)
        if x.shape[1] % 16:
            x = F.pad(x, (0, 0, 0, 16 - x.shape[1] % 16))
        return x, torch.arange(x.shape[1], device=device)[None, :] < lengths[:, None]

    def forward(self, clips, device, dtype):
        """clips: list of float32 arrays. returns kana log-probabilities, english log-probabilities, singing and
        vowel probabilities, every 20 ms."""
        features, valid = self.features(clips, device)
        with torch.autocast("cuda", dtype=dtype, enabled=device.type == "cuda"):
            coarse = self.encoder(features, valid).transpose(1, 2)
            frames = max(max(1, min(coarse.shape[-1] * 4, int(round(len(clip) * 1000.0 / SAMPLE_RATE / 20.0))))
                         for clip in clips)
            hidden = self.upsample(upsample(coarse.float(), frames))
            x = hidden.transpose(1, 2)
            kana = F.log_softmax(self.kana(x).float(), dim=-1)
            vowel = F.softmax(self.vowel(x.float()), dim=-1)
        english = F.log_softmax(self.english(x.float().transpose(1, 2)), dim=-1)
        chance = kana.exp()
        entropy = -(chance * kana).sum(dim=-1, keepdim=True) / math.log(kana.shape[-1])
        clarity = torch.cat([chance[..., 0:1], chance[..., 1:].max(dim=-1, keepdim=True).values, entropy], dim=-1)
        voice = torch.sigmoid(self.voice(torch.cat([hidden.float(), clarity.transpose(1, 2)], dim=1)))
        return kana, english, voice, vowel


def upsample(x, frames):
    # 80 ms frames to 20 ms by linear interpolation
    position = (torch.arange(frames, device=x.device, dtype=torch.float32) * 20.0) / 80.0
    left = position.floor().long().clamp(0, x.shape[-1] - 1)
    right = (left + 1).clamp(0, x.shape[-1] - 1)
    weight = (position - left.float()).clamp(0.0, 1.0)[None, None, :]
    return x[:, :, left] * (1.0 - weight) + x[:, :, right] * weight


class SideReader(nn.Module):
    """reads its own tokens, english phonemes and singing from raw audio."""

    def __init__(self, encoder, tokens):
        super().__init__()
        self.encoder = encoder
        self.tokens = nn.Linear(encoder.config.hidden_size, tokens)
        self.voice = voice_head(encoder.config.hidden_size)
        self.english = english_head(encoder.config.hidden_size)

    def forward(self, audio, mask, dtype, tokens, english):
        """returns token log-probabilities (when `tokens`), singing probabilities and english log-probabilities (when
        `english`), every 20 ms."""
        with torch.autocast("cuda", dtype=dtype, enabled=audio.device.type == "cuda"):
            hidden = self.encoder(audio, attention_mask=mask).last_hidden_state
            scores = F.log_softmax(self.tokens(hidden).float(), dim=-1) if tokens else None
        hidden = hidden.float()
        voice = torch.sigmoid(self.voice(hidden.transpose(1, 2)))
        phonemes = F.log_softmax(self.english(hidden.transpose(1, 2)), dim=-1) if english else None
        return scores, voice, phonemes


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        shared = {"mask_time_prob": 0.0, "mask_feature_prob": 0.0}
        self.main = MainReader()
        self.letters = SideReader(Wav2Vec2Model(Wav2Vec2Config(
            hidden_size=1024, num_hidden_layers=24, num_attention_heads=16, intermediate_size=4096,
            conv_bias=True, feat_extract_norm="layer", do_stable_layer_norm=True, **shared,
        )), 32)
        self.syllables = SideReader(HubertModel(HubertConfig(**shared)), 161)
        self.device = torch.device("cpu")
        # what the readers compute in
        self.dtype = torch.bfloat16

    def place(self, device="cuda"):
        """move the model to `device`. it computes in bfloat16, which the gpu has to support natively."""
        device = torch.device(device)
        for reader in (self.main, self.letters, self.syllables):
            reader.to(device)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.device = device
        return self


def load(path=None, device="cuda"):
    """the model from the safetensors file at `path` (downloaded once when none is given). with device="cpu" nothing
    touches cuda, so the result can go into a memory snapshot; call `place("cuda")` on it afterwards."""
    if path is None:
        path = MODEL_DIR / f"{WEIGHTS_SHA256[:16]}.safetensors"
        if not path.is_file():
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(WEIGHTS_URL, str(path), hash_prefix=WEIGHTS_SHA256)
    state = load_file(path, device="cpu")
    for name, tensor in state.items():
        # the side readers compute in float32
        if name.startswith(("letters.", "syllables.")):
            state[name] = tensor.float()
    with torch.device("meta"):
        model = Model()
    model.load_state_dict(state, strict=True, assign=True)
    model.main.encoder.register_buffer("positions", relative_positions(), persistent=False)
    model.eval().requires_grad_(False)
    return model.place(device) if device != "cpu" else model

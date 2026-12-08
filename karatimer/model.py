import math
import os
from functools import cache
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from transformers import HubertConfig, HubertModel, Wav2Vec2Config, Wav2Vec2Model

SAMPLE_RATE = 16_000
WEIGHTS_URL = "https://github.com/Jerry-at-GH/karatimer/releases/download/v1.0/karatimer.safetensors"
WEIGHTS_SHA256 = "456dd3dfae7e89e65da0257d925cbc1573922ef4ddae87afc12a6457eca8c1c6"
MODEL_DIR = Path(os.environ.get(
    "KARATIMER_MODEL_DIR",
    Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "karatimer",
)).expanduser()

WIDTH = 1024
HEADS = 8


def autocast():
    return torch.autocast("cuda", dtype=torch.bfloat16)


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
        self.position = nn.Linear(WIDTH, WIDTH, bias=False)
        self.output = nn.Linear(WIDTH, WIDTH, bias=False)
        self.content_bias = nn.Parameter(torch.empty(HEADS, WIDTH // HEADS))
        self.position_bias = nn.Parameter(torch.empty(HEADS, WIDTH // HEADS))

    def forward(self, x, positions, padded):
        x = self.norm(x)
        batch, frames, _ = x.shape
        query = self.query(x).view(batch, frames, HEADS, -1)
        key = self.key(x).view(batch, frames, HEADS, -1).transpose(1, 2)
        value = self.value(x).view(batch, frames, HEADS, -1).transpose(1, 2)
        position = self.position(positions).view(batch, -1, HEADS, WIDTH // HEADS).transpose(1, 2)
        content = (query + self.content_bias).transpose(1, 2) @ key.transpose(2, 3)
        relative = (query + self.position_bias).transpose(1, 2) @ position.transpose(2, 3)
        relative = F.pad(relative, (1, 0)).view(batch, HEADS, -1, frames)[:, :, 1:]
        relative = relative.view(batch, HEADS, frames, -1)[..., :frames]
        scores = (content + relative) / math.sqrt(WIDTH // HEADS)
        mask = padded[:, None] | padded
        weights = scores.masked_fill(mask, -10000.0).softmax(-1, dtype=torch.float32).masked_fill(mask, 0.0)
        x = weights.to(query.dtype) @ value
        return self.output(x.transpose(1, 2).reshape(batch, frames, WIDTH))


class Convolution(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.expand = nn.Conv1d(WIDTH, 2 * WIDTH, 1, bias=False)
        self.depthwise = nn.Conv1d(WIDTH, WIDTH, 9, padding=4, groups=WIDTH, bias=False)
        self.depthwise_norm = nn.LayerNorm(WIDTH)
        self.project = nn.Conv1d(WIDTH, WIDTH, 1, bias=False)

    def forward(self, x, padded):
        x = F.glu(self.expand(self.norm(x).transpose(1, 2)), dim=1).masked_fill(padded, 0.0)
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

    def forward(self, x, positions, padded):
        x = x + 0.5 * self.before(x)
        x = x + self.attention(x, positions, padded)
        x = x + self.convolution(x, padded)
        return self.norm(x + 0.5 * self.after(x))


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
        x = self.project(self.subsample(features[:, None]).transpose(1, 2).flatten(2))
        batch, frames, _ = x.shape
        for _ in range(3):
            valid = (valid + 1) // 2
        padded = torch.arange(frames, device=x.device) >= valid
        offsets = torch.arange(frames - 1, -frames, -1, dtype=torch.float32)[:, None]
        rates = torch.exp(torch.arange(0, WIDTH, 2, dtype=torch.float32) * -(math.log(10000.0) / WIDTH))
        positions = torch.stack((torch.sin(offsets * rates), torch.cos(offsets * rates)), -1).flatten(1)
        positions = positions.to(x).expand(batch, -1, -1)
        for block in self.blocks:
            x = block(x, positions, padded)
        return x


class Voice(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(width, 192, 5, padding=2), nn.GroupNorm(8, 192), nn.SiLU(),
            nn.Conv1d(192, 192, 3, padding=1), nn.GroupNorm(8, 192), nn.SiLU(),
        )
        self.gru = nn.GRU(192, 128, num_layers=2, batch_first=True, bidirectional=True)
        self.output = nn.Linear(256, 3)

    def forward(self, x):
        return self.output(self.gru(self.layers(x).transpose(1, 2))[0]).sigmoid()


class MainReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mel", torch.empty(80, 257))
        self.encoder = Encoder()
        self.upsample = nn.Sequential(nn.Conv1d(WIDTH, 256, 3, padding=1), nn.GroupNorm(8, 256), nn.GELU())
        self.kana = nn.Linear(256, 83)
        self.latin = nn.Linear(256, 28)
        self.vowel = nn.Linear(256, 8)
        self.voice = Voice(259)

    def features(self, audio):
        valid = audio.shape[1] // 160
        audio = torch.cat((audio[:, :1], audio[:, 1:] - 0.97 * audio[:, :-1]), 1)
        window = torch.hann_window(400, periodic=False).to(audio.device)
        spectrum = torch.stft(audio, 512, 160, 400, window, pad_mode="constant", return_complex=True)
        power = torch.view_as_real(spectrum).pow(2).sum(-1).sqrt().pow(2)
        x = torch.log(self.mel @ power + 2**-24)[..., :valid]
        x = x - x.sum(2, keepdim=True) / valid
        deviation = torch.sqrt(x.pow(2).sum(2, keepdim=True) / max(1, valid - 1)) + 1e-5
        return F.pad(x / deviation, (0, 16 - valid % 16)).transpose(1, 2), valid

    def forward(self, audio):
        features, valid = self.features(audio)
        with autocast():
            coarse = self.encoder(features, valid).transpose(1, 2).float()
            frames = max(1, round(audio.shape[1] / 320))
            position = torch.arange(frames, device=audio.device, dtype=torch.float32) * 20.0 / 80.0
            left = position.long().clamp(max=coarse.shape[2] - 1)
            right = (left + 1).clamp(max=coarse.shape[2] - 1)
            weight = (position - left).clamp(0, 1)
            hidden = self.upsample(coarse[..., left] * (1 - weight) + coarse[..., right] * weight)
            x = hidden.transpose(1, 2)
            kana = self.kana(x).float().log_softmax(-1)
            latin = self.latin(x).float().log_softmax(-1)
            vowel = self.vowel(x.float()).softmax(-1)
        chance = kana.exp()
        entropy = -(chance * kana).sum(-1, keepdim=True) / math.log(kana.shape[-1])
        clarity = torch.cat((chance[..., :1], chance[..., 1:].amax(-1, keepdim=True), entropy), -1)
        voice = self.voice(torch.cat((hidden.float(), clarity.transpose(1, 2)), 1))
        return kana, latin, vowel, voice


class SideReader(nn.Module):
    def __init__(self, encoder, tokens):
        super().__init__()
        self.encoder = encoder
        self.tokens = nn.Linear(encoder.config.hidden_size, tokens)
        self.voice = Voice(encoder.config.hidden_size)

    def forward(self, audio, mask):
        with autocast():
            hidden = self.encoder(audio, attention_mask=mask).last_hidden_state
            tokens = self.tokens(hidden).float().log_softmax(-1)
        return tokens, self.voice(hidden.float().transpose(1, 2))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        shared = {"mask_time_prob": 0.0, "mask_feature_prob": 0.0, "attn_implementation": "sdpa"}
        self.main = MainReader()
        self.letters = SideReader(Wav2Vec2Model(Wav2Vec2Config(
            hidden_size=1024, num_hidden_layers=24, num_attention_heads=16, intermediate_size=4096,
            conv_bias=True, feat_extract_norm="layer", do_stable_layer_norm=True, **shared,
        )), 32)
        self.syllables = SideReader(HubertModel(HubertConfig(**shared)), 161)


@cache
def load():
    path = MODEL_DIR / f"{WEIGHTS_SHA256[:16]}.safetensors"
    if not path.is_file():
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(WEIGHTS_URL, str(path), hash_prefix=WEIGHTS_SHA256)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    with torch.device("meta"):
        model = Model()
    model.load_state_dict(load_file(path, device="cuda"), assign=True)
    return model.eval().requires_grad_(False)

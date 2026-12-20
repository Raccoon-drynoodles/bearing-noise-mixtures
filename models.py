"""Two-branch classifier and noise-family gate.

The intermediate constructors preserve the order of random draws used
for the reference initial weights. Only the final classifier is fitted.
"""

import torch
from torch import nn
from torch.nn import functional as F


class AffinityGatingNetwork(nn.Module):
    def __init__(self, input_dim, num_experts, top_k=2, task_num=4):
        super(AffinityGatingNetwork, self).__init__()
        self.gate = nn.Linear(input_dim, num_experts)
        self.task_affinity = nn.Parameter(
            torch.ones(task_num + 1, num_experts) / num_experts
        )
        if not 1 <= top_k <= num_experts:
            raise ValueError("top_k must be between 1 and num_experts")
        self.top_k = top_k
        self.num_experts = num_experts
        self.task_num = task_num


class ChannelShrinkage(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.threshold = nn.Sequential(
            nn.Linear(channels, max(channels // 4, 4)),
            nn.ReLU(),
            nn.Linear(max(channels // 4, 4), channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        magnitude = x.abs().mean(dim=-1)
        threshold = (magnitude * self.threshold(magnitude)).unsqueeze(-1)
        return x.sign() * F.relu(x.abs() - threshold)


class ShrinkageBlock(nn.Module):
    def __init__(self, incoming, outgoing, stride=1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(incoming, outgoing, 5, stride=stride, padding=2, bias=False),
            nn.BatchNorm1d(outgoing),
            nn.ReLU(),
            nn.Conv1d(outgoing, outgoing, 3, padding=1, bias=False),
            nn.BatchNorm1d(outgoing),
        )
        self.shrink = ChannelShrinkage(outgoing)
        self.skip = (
            nn.Identity()
            if incoming == outgoing and stride == 1
            else nn.Sequential(
                nn.Conv1d(incoming, outgoing, 1, stride=stride, bias=False),
                nn.BatchNorm1d(outgoing),
            )
        )

    def forward(self, x):
        return F.relu(self.skip(x) + self.shrink(self.body(x)))


class CompactExpert(nn.Module):
    def __init__(self, incoming, hidden, classes, angles):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(incoming, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU()
        )
        self.head = nn.Linear(hidden, classes * 2 + 1 + angles)

    def forward(self, x):
        return self.head(self.backbone(x))


class DRSNMoEBearingDiagnoser(nn.Module):
    def __init__(
        self,
        num_classes=4,
        num_experts=8,
        top_k=2,
        hidden_dim=64,
        feature_dim=64,
        num_angle_classes=4,
        variant="drsn_spectral",
        **kwargs,
    ):
        super().__init__()
        self.num_classes, self.num_experts, self.top_k = num_classes, num_experts, top_k
        self.num_angle_classes, self.variant = num_angle_classes, variant
        self.diameter_scale = 0.021
        self.time_feature_extractor = nn.Sequential(
            nn.Conv1d(1, 12, 31, stride=8, padding=15, bias=False),
            nn.BatchNorm1d(12),
            nn.ReLU(),
            ShrinkageBlock(12, 16, 2),
            ShrinkageBlock(16, 24, 2),
            ShrinkageBlock(24, 32, 2),
        )
        self.time_projection = nn.Linear(96, feature_dim)
        if variant in ("drsn_spectral", "spectral", "drsn_stability"):
            self.spectral_encoder = nn.Sequential(
                nn.Conv1d(1, 8, 7, stride=2, padding=3),
                nn.BatchNorm1d(8),
                nn.SiLU(),
                nn.Conv1d(8, 12, 5, stride=2, padding=2),
                nn.BatchNorm1d(12),
                nn.SiLU(),
                nn.AdaptiveAvgPool1d(32),
                nn.Flatten(),
                nn.Linear(384, feature_dim),
                nn.SiLU(),
            )
        if variant == "drsn_stability":
            self.stability_gate = nn.Sequential(
                nn.Linear(3, 16), nn.SiLU(), nn.Linear(16, feature_dim)
            )
            nn.init.zeros_(self.stability_gate[-1].weight)
            nn.init.zeros_(self.stability_gate[-1].bias)
        inputs = (
            feature_dim * 2
            if variant in ("drsn_spectral", "drsn_stability")
            else feature_dim
        )
        self.feature_fusion = nn.Sequential(
            nn.Linear(inputs, feature_dim), nn.LayerNorm(feature_dim), nn.SiLU()
        )
        self.experts = nn.ModuleList(
            [
                CompactExpert(feature_dim, hidden_dim, num_classes, num_angle_classes)
                for _ in range(num_experts)
            ]
        )
        self.gate = AffinityGatingNetwork(
            feature_dim, num_experts, top_k, task_num=num_classes
        )


class SharedHeadModel(nn.Module):
    def __init__(self, source, spectral):
        super().__init__()
        self.time = source.time_feature_extractor
        self.project = source.time_projection
        self.spectral = source.spectral_encoder if spectral else None
        if spectral:
            self.fusion = source.feature_fusion
        else:
            for block in self.time:
                if isinstance(block, ShrinkageBlock):
                    block.shrink = nn.Identity()
            self.fusion = nn.Sequential(nn.Linear(64, 64), nn.LayerNorm(64), nn.SiLU())
        self.head = nn.Sequential(
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, 13),
        )


def fault_scores(binary):
    return torch.stack([v[:, 1] - v[:, 0] for v in binary], -1)


def make_model(kind, seed):
    assert kind == "dual"
    torch.manual_seed(seed)
    return SharedHeadModel(DRSNMoEBearingDiagnoser(variant="drsn_stability"), True)


KINDS = ("joint",)


class ConditionalModel(nn.Module):
    """Initialize common layers from the seed-matched, untrained dual model."""

    def __init__(self, kind, seed):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(kind)
        dual = make_model("dual", seed)
        self.time, self.project = dual.time, dual.project
        self.spectral, self.fusion = dual.spectral, dual.fusion
        self.hidden = dual.head[:-1]
        self.with_size = kind in ("size", "joint")
        self.with_position = kind in ("position", "joint")
        old = dual.head[-1]
        self.class_head = nn.Linear(64, 8)
        self.size_head = nn.Linear(64, 3 if self.with_size else 1)
        self.position_head = nn.Linear(64, 3 if self.with_position else 4)
        with torch.no_grad():
            self.class_head.weight.copy_(old.weight[:8])
            self.class_head.bias.copy_(old.bias[:8])
            if not self.with_size:
                self.size_head.weight.copy_(old.weight[8:9])
                self.size_head.bias.copy_(old.bias[8:9])
            start = 10 if self.with_position else 9
            self.position_head.weight.copy_(old.weight[start:])
            self.position_head.bias.copy_(old.bias[start:])
        self.register_buffer("inch_sizes", torch.tensor([0.007, 0.014, 0.021]))


def log_power_spectrum(x):
    power = torch.fft.rfft(x.float(), dim=-1).abs().square()
    return torch.log1p(power / (power.mean(-1, keepdim=True) + 1e-6))


class Classifier(nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.base = ConditionalModel("joint", seed)
        first = self.base.spectral[0]
        self.base.spectral[0] = nn.Conv1d(
            3,
            first.out_channels,
            first.kernel_size,
            stride=first.stride,
            padding=first.padding,
            bias=first.bias is not None,
        )

    def forward(self, x, condition=None):
        x = x.squeeze(1) if x.ndim == 3 else x
        t = self.base.time(x.unsqueeze(1))
        temporal = self.base.project(
            torch.cat((t.mean(-1), t.amax(-1), t.std(-1, unbiased=False)), -1)
        )
        q = log_power_spectrum(x)
        spectral_in = torch.stack((q, torch.zeros_like(q), torch.ones_like(q)), 1)
        latent = self.base.hidden(
            self.base.fusion(torch.cat((temporal, self.base.spectral(spectral_in)), -1))
        )
        binary = self.base.class_head(latent).reshape(-1, 4, 2).unbind(1)
        scores = fault_scores(binary)
        pf = 1 - scores.softmax(-1)[:, 0]
        size_logits = self.base.size_head(latent)
        if self.base.with_size:
            d_hat = (size_logits.softmax(-1) * self.base.inch_sizes).sum(-1)
        else:
            d_hat = 0.021 * F.softplus(size_logits[:, 0])
        return binary, scores, pf * d_hat, size_logits, self.base.position_head(latent)


def build_model(which, seed):
    assert which == "A"
    return Classifier(seed)


def spectral_phi(x):
    # Log spectral flatness and relative mean power in the first 64 bins.
    P = torch.fft.rfft(x.float(), dim=-1).abs().square()
    flat = P.log().mean(-1) - P.mean(-1).log()
    low = P[:, : P.shape[1] // 8].mean(-1) / (P.mean(-1) + 1e-8)
    return torch.stack([flat, low], 1)


class ANMHead(nn.Module):
    """The zero output layer gives equal initial weights."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 3))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return F.softmax(self.net(spectral_phi(x)), dim=-1)

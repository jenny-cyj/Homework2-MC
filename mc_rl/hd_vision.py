"""Native high-resolution policy refinement with weakly supervised spatial attention."""
import torch
from torch import nn
from torch.nn import functional as F


def conv(cin, cout, stride=1, kernel=3):
    return nn.Sequential(nn.Conv2d(cin, cout, kernel, stride, (kernel-1)//2, bias=False),
                         nn.GroupNorm(4, cout), nn.SiLU())


class Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.path = nn.Sequential(conv(channels, channels),
                                  nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                                  nn.GroupNorm(4, channels))

    def forward(self, x):
        return F.silu(x + self.path(x))


class HDVision(nn.Module):
    """Fuse three scales and estimate four spatial distributions conditioned on state.

    The action loss supervises these maps indirectly. They are not object detections.
    """
    def __init__(self, vec_dim, num_actions):
        super().__init__()
        self.fine = nn.Sequential(conv(3, 24, 4, 4), conv(24, 32, 2), Residual(32))
        self.middle = nn.Sequential(conv(32, 48, 2), Residual(48))
        self.coarse = nn.Sequential(conv(48, 80, 2), Residual(80))
        self.lateral = nn.ModuleList(nn.Conv2d(c, 32, 1) for c in (32, 48, 80))
        self.fuse = conv(32, 32)
        self.queries = nn.Linear(vec_dim, 4*32)
        self.policy = nn.Sequential(nn.Linear(4*(32+2) + 80 + vec_dim, 192),
                                    nn.SiLU(), nn.Linear(192, num_actions))
        # A migrated checkpoint initially matches its original 64px policy exactly.
        nn.init.zeros_(self.policy[-1].weight)
        nn.init.zeros_(self.policy[-1].bias)
        self.use_amp = False

    def forward(self, pov, vec):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp and pov.is_cuda):
            x = pov.permute(0, 3, 1, 2).float() / 127.5 - 1
            fine = self.fine(x)
            mid = self.middle(fine)
            coarse = self.coarse(mid)
            size = fine.shape[-2:]
            fused = self.lateral[0](fine)
            for layer, level in zip(self.lateral[1:], (mid, coarse)):
                fused = fused + F.interpolate(layer(level), size, mode="bilinear", align_corners=False)
            features = self.fuse(fused).flatten(2)
            q = self.queries(vec).reshape(-1, 4, 32)
        # Retain coordinates even if two locations have identical appearances.
        features = features.float()
        attn = (q.float() @ features / (32 ** .5)).softmax(-1)
        y, x = torch.meshgrid(*(torch.linspace(-1, 1, n, device=pov.device) for n in size),
                              indexing="ij")
        coords = torch.stack((x, y), -1).reshape(-1, 2)
        context = torch.cat([(attn @ features.transpose(1, 2)).flatten(1),
                             (attn @ coords).flatten(1), coarse.float().mean((2, 3)), vec], 1)
        return self.policy(context)


def build_hd(source, size, freeze_base=True):
    """Upgrade the 64px practice network or resume an HD policy for offline BC."""
    from mc_rl.models import ActorCritic
    from mc_rl.features import vector_size
    from mc_rl.macros import NUM_MACROS

    if source is None:
        return ActorCritic(vector_size(), NUM_MACROS, arch="hd_cnn", pov_size=size)
    if source.arch == "practice_cnn" and source.pov_size == 64:
        model = ActorCritic(**{**source.config(), "arch": "hd_cnn", "pov_size": size})
        missing, extra = model.load_state_dict(source.state_dict(), strict=False)
        if extra or any(not k.startswith("hd.") for k in missing):
            raise ValueError("Incomplete practice checkpoint migration")
    elif source.arch == "hd_cnn" and source.pov_size == size:
        model = source
    else:
        raise ValueError("Expected a 64px practice_cnn or matching hd_cnn checkpoint")
    if freeze_base:
        model.requires_grad_(False)
        model.hd.requires_grad_(True)
    return model

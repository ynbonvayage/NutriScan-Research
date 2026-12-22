"""Models for the seen / unseen experiments. All predict the same 5 values.

  A   RGB only           ImageNet ResNet-50, 3-channel input
  B   RGB + depth        ImageNet ResNet-50, 4-channel input (early fusion):
                         the first conv gets a 4th input channel whose weights
                         start as the mean of the pretrained RGB weights
  B+  RGB + depth        two branches (late fusion), stands in for the
                         "RGB-D fusion network" [2]: ResNet-50 on RGB,
                         ResNet-18 on depth (1 channel), features concatenated
                         and passed to a small MLP head. No ingredient input.

Experiment 3 (frozen backbones, RGB only, only the MLP head is trained):
  Afrozen  ImageNet ResNet-50, frozen        same network as A, but not fine-tuned
  Dino     DINOv2 ViT-B/14, frozen           self-supervised on 142M curated images;
                                             features = [CLS token, mean patch token]
Comparing Dino with Afrozen asks whether broader pretraining (not fine-tuning)
helps on unseen food. Only the head is saved in checkpoints (see head_only_state).

Research additions (see RESEARCH_PLAN.md):
  B0          as B, but the depth filter of conv1 starts at zero, so training starts
              exactly from model A (control for B's initialisation, P0.5)
  AplusGray   B+ architecture, the second branch sees the grayscale photo instead of depth
  AplusZero   B+ architecture, the second branch sees zeros (capacity controls, P0.4)
  BplusH      B+ on a height map (table plane removed) plus a log-volume scalar (P1.2)
  BplusDA     B+ on depth estimated from the photo by Depth Anything V2 (P2.3)
              (same network as Bplus; only the depth file differs)
  DinoFT      DINOv2 ViT-B/14, fine-tuned, RGB only (P1.3)
  DinoFTplus  DINOv2 ViT-B/14 on RGB + ResNet-18 on depth, late fusion, fine-tuned (P1.3)
  MLF         multi-level RGB-D fusion in the style of published RGB-D nutrition networks
              (multimodal fusion at every stage + multi-scale pooling): the depth feature of
              each ResNet-18 stage is gated by channel attention and added into the matching
              ResNet-50 stage, so later RGB stages see depth; pooled features of all four
              fused stages go to the head. The depth projections start at zero, so training
              starts from model A's features (stronger-fusion check, reviewer request)
  MLFgray     MLF architecture, the second branch sees the grayscale photo instead of depth
  MLFzero     MLF architecture, the second branch sees zeros (capacity controls for MLF)
Extra scalar inputs (the volume) travel as a constant extra image channel, so every
crop/flip/rotation leaves them unchanged; models read them from pixel (0, 0).
"""
import torch
import torch.nn as nn
import torchvision.models as tvm


def _resnet50(pretrained):
    return tvm.resnet50(weights="IMAGENET1K_V2" if pretrained else None)


def _resnet18(pretrained):
    return tvm.resnet18(weights="IMAGENET1K_V1" if pretrained else None)


def _widen_conv1(net, in_ch, zero_extra=False):
    """Replace conv1 to take `in_ch` channels, reusing the RGB filters.
    Extra channels start as the mean RGB filter, or at zero if `zero_extra`."""
    old = net.conv1
    new = nn.Conv2d(in_ch, old.out_channels, old.kernel_size, old.stride, old.padding, bias=False)
    with torch.no_grad():
        w = old.weight
        mean = w.mean(dim=1, keepdim=True)
        if in_ch == 1:
            new.weight.copy_(mean)
        else:
            new.weight[:, :3] = w
            new.weight[:, 3:] = 0.0 if zero_extra else mean.repeat(1, in_ch - 3, 1, 1)
    net.conv1 = new


class EarlyFusion(nn.Module):
    """Models A (3 channels) and B (4 channels)."""

    def __init__(self, in_ch, n_out, pretrained, zero_extra=False):
        super().__init__()
        self.net = _resnet50(pretrained)
        if in_ch != 3:
            _widen_conv1(self.net, in_ch, zero_extra)
        self.net.fc = nn.Linear(self.net.fc.in_features, n_out)

    def forward(self, x):
        return self.net(x)


class LateFusion(nn.Module):
    """Model B+ and its variants: separate RGB and second branches, fused before the head.

    second = "depth" (channel 3), "gray" (grayscale photo) or "zero" (all zeros).
    rgb = "resnet50" or "dinov2" (fine-tuned ViT-B/14).
    n_scalar extra scalar inputs are read from channels 4.. at pixel (0, 0).
    """

    def __init__(self, n_out, pretrained, second="depth", rgb="resnet50", n_scalar=0):
        super().__init__()
        self.second, self.rgb_kind, self.n_scalar = second, rgb, n_scalar
        if rgb == "dinov2":
            self.rgb = _Dino(pretrained)
            dim = self.rgb.dim
        else:
            self.rgb = _resnet50(pretrained)
            self.rgb.fc = nn.Identity()                 # 2048-d
            dim = 2048
        self.dep = _resnet18(pretrained)
        _widen_conv1(self.dep, 1)
        self.dep.fc = nn.Identity()                     # 512-d
        self.head = nn.Sequential(
            nn.Linear(dim + 512 + n_scalar, 512), nn.ReLU(inplace=True), nn.Dropout(0.2),
            nn.Linear(512, n_out))

    def forward(self, x):
        rgb = x[:, :3]
        if self.second == "depth":
            d = x[:, 3:4]
        elif self.second == "gray":
            d = rgb.mean(1, keepdim=True)
        else:
            d = torch.zeros_like(rgb[:, :1])
        feats = [self.rgb(rgb), self.dep(d)]
        if self.n_scalar:
            feats.append(x[:, 4:4 + self.n_scalar, 0, 0])
        return self.head(torch.cat(feats, dim=1))


class MultiLevelFusion(nn.Module):
    """Model MLF: depth injected into every RGB stage, multi-scale head (see module doc)."""

    def __init__(self, n_out, pretrained, second="depth"):
        super().__init__()
        self.second = second                             # "depth", or "gray"/"zero" (capacity controls)
        r, d = _resnet50(pretrained), _resnet18(pretrained)
        _widen_conv1(d, 1)
        self.rgb_stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.dep_stem = nn.Sequential(d.conv1, d.bn1, d.relu, d.maxpool)
        self.rgb_stages = nn.ModuleList([r.layer1, r.layer2, r.layer3, r.layer4])
        self.dep_stages = nn.ModuleList([d.layer1, d.layer2, d.layer3, d.layer4])
        rc, dc = (256, 512, 1024, 2048), (64, 128, 256, 512)
        self.proj = nn.ModuleList()
        self.gate = nn.ModuleList()
        for a, b in zip(rc, dc):
            bn = nn.BatchNorm2d(a)
            nn.init.zeros_(bn.weight)                    # zero output at start: begins at model A
            self.proj.append(nn.Sequential(nn.Conv2d(b, a, 1, bias=False), bn))
            self.gate.append(nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(a + b, a // 8, 1),
                                           nn.ReLU(inplace=True), nn.Conv2d(a // 8, a, 1), nn.Sigmoid()))
        self.reduce = nn.ModuleList([nn.Linear(c, 256) for c in rc])
        self.head = nn.Sequential(nn.Linear(4 * 256, 512), nn.ReLU(inplace=True), nn.Dropout(0.2),
                                  nn.Linear(512, n_out))

    def forward(self, x):
        rgb = x[:, :3]
        if self.second == "depth":
            d = x[:, 3:4]
        elif self.second == "gray":
            d = rgb.mean(1, keepdim=True)
        else:
            d = torch.zeros_like(rgb[:, :1])
        h, g = self.rgb_stem(rgb), self.dep_stem(d)
        pooled = []
        for rs, ds, pj, gt, rd in zip(self.rgb_stages, self.dep_stages, self.proj, self.gate, self.reduce):
            h, g = rs(h), ds(g)
            h = h + gt(torch.cat([h, g], 1)) * pj(g)
            pooled.append(torch.relu(rd(h.mean((2, 3)))))
        return self.head(torch.cat(pooled, 1))


class _Dino(nn.Module):
    """DINOv2 ViT-B/14 feature extractor: [CLS token, mean patch token]."""

    def __init__(self, pretrained):
        super().__init__()
        self.net = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14", pretrained=pretrained)
        self.dim = 2 * self.net.embed_dim

    def forward(self, x):
        f = self.net.forward_features(x)
        return torch.cat([f["x_norm_clstoken"], f["x_norm_patchtokens"].mean(1)], dim=1)


class DinoFT(nn.Module):
    """DINOv2 fine-tuned end to end, RGB only, MLP head."""

    def __init__(self, n_out, pretrained):
        super().__init__()
        self.rgb = _Dino(pretrained)
        self.head = nn.Sequential(nn.Linear(self.rgb.dim, 512), nn.ReLU(inplace=True), nn.Dropout(0.2),
                                  nn.Linear(512, n_out))

    def forward(self, x):
        return self.head(self.rgb(x[:, :3]))


class FrozenBackbone(nn.Module):
    """Frozen feature extractor + trainable MLP head. The backbone stays in eval mode."""

    frozen_prefix = "backbone."

    def __init__(self, kind, n_out, pretrained):
        super().__init__()
        self.kind = kind
        if kind == "resnet50":
            self.backbone = _resnet50(pretrained)
            self.backbone.fc = nn.Identity()
            dim = 2048
        elif kind == "dinov2":
            self.backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14", pretrained=pretrained)
            dim = 2 * self.backbone.embed_dim                         # CLS + mean patch token
        else:
            raise ValueError(kind)
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.head = nn.Sequential(
            nn.Linear(dim, 512), nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(512, n_out))

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()                                          # no BN/dropout updates
        return self

    def forward(self, x):
        with torch.no_grad():
            if self.kind == "dinov2":
                f = self.backbone.forward_features(x)
                feat = torch.cat([f["x_norm_clstoken"], f["x_norm_patchtokens"].mean(1)], dim=1)
            else:
                feat = self.backbone(x)
        return self.head(feat.float())


def head_only_state(model):
    """State dict without the frozen backbone (it is reloaded from the pretrained weights)."""
    sd = model.state_dict()
    prefix = getattr(model, "frozen_prefix", None)
    return {k: v for k, v in sd.items() if not (prefix and k.startswith(prefix))}


# name -> (in_channels needed from the data: "rgb", "depth"; n_scalar)
SPECS = {
    "A": ("rgb", 0), "B": ("depth", 0), "B0": ("depth", 0), "Bplus": ("depth", 0),
    "Afrozen": ("rgb", 0), "Dino": ("rgb", 0),
    "AplusGray": ("rgb", 0), "AplusZero": ("rgb", 0),
    "BplusH": ("depth", 1), "BplusDA": ("depth", 0),
    "DinoFT": ("rgb", 0), "DinoFTplus": ("depth", 0),
    "MLF": ("depth", 0), "MLFgray": ("rgb", 0), "MLFzero": ("rgb", 0),
}


def build_model(name, n_out=5, pretrained=True):
    if name == "A":
        return EarlyFusion(3, n_out, pretrained)
    if name == "B":
        return EarlyFusion(4, n_out, pretrained)
    if name == "B0":
        return EarlyFusion(4, n_out, pretrained, zero_extra=True)
    if name in ("Bplus", "BplusDA"):
        return LateFusion(n_out, pretrained)
    if name == "AplusGray":
        return LateFusion(n_out, pretrained, second="gray")
    if name == "AplusZero":
        return LateFusion(n_out, pretrained, second="zero")
    if name == "BplusH":
        return LateFusion(n_out, pretrained, n_scalar=1)
    if name == "MLF":
        return MultiLevelFusion(n_out, pretrained)
    if name == "MLFgray":
        return MultiLevelFusion(n_out, pretrained, second="gray")
    if name == "MLFzero":
        return MultiLevelFusion(n_out, pretrained, second="zero")
    if name == "DinoFT":
        return DinoFT(n_out, pretrained)
    if name == "DinoFTplus":
        return LateFusion(n_out, pretrained, rgb="dinov2")
    if name == "Afrozen":
        return FrozenBackbone("resnet50", n_out, pretrained)
    if name == "Dino":
        return FrozenBackbone("dinov2", n_out, pretrained)
    raise ValueError(f"unknown model {name!r}; use one of {sorted(SPECS)}")


def uses_depth(name):
    return SPECS[name][0] == "depth"


def n_scalar(name):
    return SPECS[name][1]


def head_module(model):
    """The final trainable head (used by --head-only fine-tuning)."""
    if isinstance(model, EarlyFusion):
        return model.net.fc
    return model.head


def feature_parts(model):
    """(module whose INPUT is the penultimate feature, {name: column slice}) for --save-features.
    Late fusion splits the feature into its RGB and second-branch parts."""
    if isinstance(model, EarlyFusion):
        return model.net.fc, {"all": slice(None)}
    if isinstance(model, LateFusion):
        d = model.head[0].in_features - 512 - model.n_scalar
        return model.head[0], {"all": slice(None), "rgb": slice(0, d), "depth": slice(d, d + 512)}
    if isinstance(model, MultiLevelFusion):
        return model.head[0], {"all": slice(None)}
    return model.head[0], {"all": slice(None)}


def backbone_params(model):
    """Parameters of a DINOv2 backbone being fine-tuned (they get a lower learning rate)."""
    return [p for n, p in model.named_parameters() if n.startswith("rgb.net.")]

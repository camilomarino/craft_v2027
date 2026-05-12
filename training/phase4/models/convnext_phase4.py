from __future__ import annotations

import sys
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from training.common.checkpoints import (
    get_model_state,
    load_checkpoint,
    save_checkpoint,
)
from training.common.interfaces import (
    CharacterBoxPrediction,
    DetectionTarget,
    DetectorModel,
    EvalImageInfo,
    ModelBatch,
    ModelOutputs,
)
from training.craft.src.craftlab.models.craft_base import CraftPostprocessConfig
from training.craft.src.craftlab.paths import training_root

_TRAINING_ROOT = training_root()
if str(_TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(_TRAINING_ROOT))

from data import imgproc


@dataclass(frozen=True)
class ConvNextCraftPostprocessConfig(CraftPostprocessConfig):
    min_component_size: int = 10


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        return x.permute(0, 3, 1, 2).contiguous()


class GRN(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(channels))
        self.beta = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gx = torch.norm(x, p=2, dim=(1, 2), keepdim=True)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + self.eps)
        return self.gamma * (x * nx) + self.beta + x


class ConvNextV2Block(nn.Module):
    def __init__(self, channels: int, expansion: int = 4) -> None:
        super().__init__()
        hidden = channels * expansion
        self.dwconv = nn.Conv2d(
            channels,
            channels,
            kernel_size=7,
            padding=3,
            groups=channels,
        )
        self.norm = nn.LayerNorm(channels, eps=1e-6)
        self.pwconv1 = nn.Linear(channels, hidden)
        self.act = nn.GELU()
        self.grn = GRN(hidden)
        self.pwconv2 = nn.Linear(hidden, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.grn(x)
        x = self.pwconv2(x)
        x = x.permute(0, 3, 1, 2).contiguous()
        return shortcut + x


class NativeConvNextV2Encoder(nn.Module):
    """Small ConvNeXtV2-compatible encoder for offline tests and ablations.

    Full training configs use the Hugging Face ConvNeXtV2 implementation so they
    can load published pretrained weights. This native path keeps smoke tests
    independent from optional network/download dependencies.
    """

    def __init__(self, depths: list[int], dims: list[int]) -> None:
        super().__init__()
        if len(depths) != 4 or len(dims) != 4:
            raise ValueError("ConvNeXtV2 encoder expects four depths and four dims.")
        self.channels = list(dims)
        self.stem = nn.Sequential(
            nn.Conv2d(3, dims[0], kernel_size=4, stride=4),
            LayerNorm2d(dims[0]),
        )
        self.stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        for stage_index, (depth, dim) in enumerate(zip(depths, dims)):
            self.stages.append(
                nn.Sequential(*[ConvNextV2Block(dim) for _ in range(int(depth))])
            )
            if stage_index < 3:
                self.downsamples.append(
                    nn.Sequential(
                        LayerNorm2d(dim),
                        nn.Conv2d(dim, dims[stage_index + 1], kernel_size=2, stride=2),
                    )
                )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        features: list[torch.Tensor] = []
        x = self.stem(x)
        for stage_index, stage in enumerate(self.stages):
            x = stage(x)
            features.append(x)
            if stage_index < len(self.downsamples):
                x = self.downsamples[stage_index](x)
        return features


class HFConvNextV2Encoder(nn.Module):
    def __init__(
        self,
        *,
        pretrained_name: str | None,
        depths: list[int],
        dims: list[int],
    ) -> None:
        super().__init__()
        try:
            from transformers import ConvNextV2Config, ConvNextV2Model
        except ImportError as exc:
            raise ImportError(
                "Phase3 ConvNeXtV2 pretrained/full configs require transformers. "
                "Install the repo requirements before running this config."
            ) from exc

        if pretrained_name:
            self.model = ConvNextV2Model.from_pretrained(
                pretrained_name,
                output_hidden_states=True,
            )
        else:
            config = ConvNextV2Config(
                hidden_sizes=list(dims),
                depths=list(depths),
            )
            self.model = ConvNextV2Model(config)
        self.channels = list(getattr(self.model.config, "hidden_sizes", dims))

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        outputs = self.model(x, output_hidden_states=True, return_dict=True)
        hidden_states = [
            state for state in getattr(outputs, "hidden_states", ()) if state.ndim == 4
        ]
        if len(hidden_states) < 4:
            last = getattr(outputs, "last_hidden_state", None)
            if last is None or last.ndim != 4:
                raise RuntimeError("ConvNeXtV2 encoder did not return 4D features.")
            hidden_states = [last]
        return hidden_states[-4:]


def _norm_layer(channels: int, norm: str) -> nn.Module:
    norm = norm.lower()
    if norm == "batchnorm":
        return nn.BatchNorm2d(channels)
    if norm == "groupnorm":
        groups = min(32, channels)
        while channels % groups != 0 and groups > 1:
            groups -= 1
        return nn.GroupNorm(groups, channels)
    if norm == "identity":
        return nn.Identity()
    raise ValueError(f"Unknown decoder norm: {norm}")


def _init_conv(conv: nn.Conv2d, *, mode: str) -> None:
    if mode == "heatmap_head":
        nn.init.normal_(conv.weight, mean=0.0, std=0.01)
    else:
        nn.init.xavier_uniform_(conv.weight)
    if conv.bias is not None:
        nn.init.zeros_(conv.bias)


def _init_norm(norm: nn.Module) -> None:
    if hasattr(norm, "weight") and norm.weight is not None:
        nn.init.ones_(norm.weight)
    if hasattr(norm, "bias") and norm.bias is not None:
        nn.init.zeros_(norm.bias)


class ConvNormAct(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int = 3,
        norm: str = "groupnorm",
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding)
        self.norm = _norm_layer(out_channels, norm)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class SeparableConvNormAct(nn.Module):
    def __init__(self, channels: int, *, norm: str = "groupnorm") -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            groups=channels,
        )
        self.pointwise = nn.Conv2d(channels, channels, kernel_size=1)
        self.norm = _norm_layer(channels, norm)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        return self.act(self.norm(x))


class LiteFPNFuse(nn.Module):
    def __init__(self, channels: int, *, norm: str = "groupnorm") -> None:
        super().__init__()
        self.smooth = SeparableConvNormAct(channels, norm=norm)

    def forward(self, high: torch.Tensor, lateral: torch.Tensor) -> torch.Tensor:
        high = F.interpolate(
            high,
            size=lateral.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        return self.smooth(high + lateral)


class ConvNextCraftDecoder(nn.Module):
    def __init__(
        self,
        encoder_channels: list[int],
        pyramid_channels: int,
        detail_channels: int,
        head_channels: int,
        decoder_norm: str = "groupnorm",
    ) -> None:
        super().__init__()
        if len(encoder_channels) != 4:
            raise ValueError("Decoder expects four encoder feature channels.")
        c1, c2, c3, c4 = encoder_channels
        pyramid_channels = int(pyramid_channels)
        detail_channels = int(detail_channels)
        head_channels = int(head_channels)
        self.shallow = nn.Sequential(
            ConvNormAct(
                3,
                detail_channels,
                kernel_size=3,
                norm=decoder_norm,
            ),
            nn.Conv2d(
                detail_channels,
                detail_channels,
                kernel_size=3,
                stride=2,
                padding=1,
            ),
            _norm_layer(detail_channels, decoder_norm),
            nn.GELU(),
            SeparableConvNormAct(detail_channels, norm=decoder_norm),
        )
        self.lateral1 = nn.Conv2d(c1, pyramid_channels, kernel_size=1)
        self.lateral2 = nn.Conv2d(c2, pyramid_channels, kernel_size=1)
        self.lateral3 = nn.Conv2d(c3, pyramid_channels, kernel_size=1)
        self.lateral4 = nn.Conv2d(c4, pyramid_channels, kernel_size=1)
        self.detail_proj = nn.Conv2d(detail_channels, pyramid_channels, kernel_size=1)
        self.fuse3 = LiteFPNFuse(pyramid_channels, norm=decoder_norm)
        self.fuse2 = LiteFPNFuse(pyramid_channels, norm=decoder_norm)
        self.fuse1 = LiteFPNFuse(pyramid_channels, norm=decoder_norm)
        self.fuse0 = LiteFPNFuse(pyramid_channels, norm=decoder_norm)
        self.conv_cls = nn.Sequential(
            SeparableConvNormAct(pyramid_channels, norm=decoder_norm),
            nn.Conv2d(pyramid_channels, head_channels, kernel_size=1),
            _norm_layer(head_channels, decoder_norm),
            nn.GELU(),
            nn.Conv2d(head_channels, 2, kernel_size=1),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        final_conv = self.conv_cls[-1]
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                _init_conv(
                    module,
                    mode="heatmap_head" if module is final_conv else "decoder",
                )
            elif isinstance(module, (nn.BatchNorm2d, nn.GroupNorm)):
                _init_norm(module)

    def forward(
        self, image: torch.Tensor, encoder_features: list[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c1, c2, c3, c4 = encoder_features
        shallow = self.shallow(image)
        y = self.lateral4(c4)
        y = self.fuse3(y, self.lateral3(c3))
        y = self.fuse2(y, self.lateral2(c2))
        y = self.fuse1(y, self.lateral1(c1))
        feature = self.fuse0(y, self.detail_proj(shallow))
        logits = self.conv_cls(feature)
        return logits, feature


class ConvNextCraftModel(DetectorModel):
    model_name = "craft_phase4_convnext"

    def __init__(
        self,
        *,
        pretrained_name: str | None = None,
        use_hf_backbone: bool = False,
        encoder_depths: list[int] | None = None,
        encoder_dims: list[int] | None = None,
        decoder_channels: list[int] | None = None,
        pyramid_channels: int | None = None,
        detail_channels: int | None = None,
        head_channels: int | None = None,
        shallow_channels: int = 32,
        decoder_norm: str = "groupnorm",
        amp: bool = False,
        postprocess: ConvNextCraftPostprocessConfig | None = None,
    ) -> None:
        super().__init__()
        depths = encoder_depths or [3, 3, 9, 3]
        dims = encoder_dims or [96, 192, 384, 768]
        decoder = decoder_channels or [256, 192, 128, 64, 32]
        if pyramid_channels is None:
            pyramid_channels = decoder[-2] if len(decoder) >= 2 else 96
        if detail_channels is None:
            detail_channels = shallow_channels
        if head_channels is None:
            head_channels = decoder[-1] if decoder else 32
        self.amp = amp
        if use_hf_backbone or pretrained_name:
            self.encoder = HFConvNextV2Encoder(
                pretrained_name=pretrained_name,
                depths=depths,
                dims=dims,
            )
        else:
            self.encoder = NativeConvNextV2Encoder(depths=depths, dims=dims)
        self.decoder = ConvNextCraftDecoder(
            encoder_channels=self.encoder.channels,
            pyramid_channels=int(pyramid_channels),
            detail_channels=int(detail_channels),
            head_channels=int(head_channels),
            decoder_norm=str(decoder_norm),
        )
        self.postprocess_config = postprocess or ConvNextCraftPostprocessConfig()

    @staticmethod
    def build_batch(
        images: torch.Tensor,
        char_heatmap: torch.Tensor | None = None,
        affinity_heatmap: torch.Tensor | None = None,
        confidence_mask: torch.Tensor | None = None,
        *,
        metadata: list[dict[str, Any]] | None = None,
    ) -> ModelBatch:
        labels: dict[str, torch.Tensor] = {}
        masks: dict[str, torch.Tensor] = {}
        if char_heatmap is not None:
            labels["char_heatmap"] = char_heatmap
        if affinity_heatmap is not None:
            labels["affinity_heatmap"] = affinity_heatmap
        if confidence_mask is not None:
            masks["confidence_mask"] = confidence_mask
        targets = []
        if labels or masks:
            targets.append(
                DetectionTarget(
                    labels=labels,
                    masks=masks,
                    metadata={"target_format": "craft_dense_heatmaps"},
                )
            )
        return ModelBatch(images=images, targets=targets, metadata=metadata or [])

    @staticmethod
    def _require_dense_supervision(
        batch: ModelBatch,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not batch.targets:
            raise ValueError(
                "ConvNextCraftModel requires dense supervision targets for training."
            )
        target = batch.targets[0]
        try:
            return (
                target.labels["char_heatmap"],
                target.labels["affinity_heatmap"],
                target.masks["confidence_mask"],
            )
        except KeyError as exc:
            raise KeyError(
                "ConvNextCraftModel training expects target labels 'char_heatmap', "
                "'affinity_heatmap', and mask 'confidence_mask'."
            ) from exc

    def forward(self, batch: ModelBatch) -> ModelOutputs:
        return self.forward_eval(batch)

    def _forward_impl(
        self,
        batch: ModelBatch,
        *,
        use_model_amp: bool = False,
    ) -> ModelOutputs:
        device_type = batch.images.device.type
        autocast_enabled = bool(use_model_amp and self.amp) and device_type == "cuda"
        forward_context = (
            torch.autocast(device_type=device_type, enabled=autocast_enabled)
            if device_type in {"cuda", "cpu"}
            else nullcontext()
        )
        with forward_context:
            features = self.encoder(batch.images)
            logits, decoder_feature = self.decoder(batch.images, features)
        char_heatmap = logits[:, 0:1, :, :]
        affinity_heatmap = logits[:, 1:2, :, :]
        return ModelOutputs(
            char_heatmap=char_heatmap,
            affinity_heatmap=affinity_heatmap,
            features={"decoder": decoder_feature},
            logits={"dense_maps": logits},
            metadata={
                "model_family": self.model_name,
                "output_stride": self.postprocess_config.output_stride,
            },
        )

    def forward_train(self, batch: ModelBatch) -> ModelOutputs:
        return self._forward_impl(batch)

    def forward_eval(self, batch: ModelBatch) -> ModelOutputs:
        return self._forward_impl(batch, use_model_amp=True)

    def prepare_eval_batch(
        self,
        image: Any,
        *,
        device: torch.device | str | None = None,
        canvas_size: int = 1280,
        mag_ratio: float = 1.5,
    ) -> tuple[ModelBatch, EvalImageInfo]:
        img_resized, target_ratio, size_heatmap = imgproc.resize_aspect_ratio(
            image,
            canvas_size,
            interpolation=imgproc.cv2.INTER_LINEAR,
            mag_ratio=mag_ratio,
        )
        ratio_h = ratio_w = 1 / target_ratio
        x = imgproc.normalize_mean_variance(img_resized)
        x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0)
        if device is not None:
            x = x.to(device)
        return (
            ModelBatch(
                images=x,
                metadata=[
                    {
                        "heatmap_height": int(size_heatmap[0]),
                        "heatmap_width": int(size_heatmap[1]),
                    }
                ],
            ),
            EvalImageInfo(
                ratio_w=ratio_w,
                ratio_h=ratio_h,
                original_height=int(image.shape[0]),
                original_width=int(image.shape[1]),
                heatmap_height=int(size_heatmap[0]),
                heatmap_width=int(size_heatmap[1]),
            ),
        )

    def compute_loss(
        self,
        outputs: ModelOutputs,
        batch: ModelBatch,
        criterion: Any,
        *,
        neg_rto: float,
        n_min_neg: int | None = None,
    ) -> torch.Tensor:
        target_char, target_affinity, confidence_mask = self._require_dense_supervision(
            batch
        )
        pred_char = outputs.char_heatmap[:, 0, :, :]
        pred_affinity = outputs.affinity_heatmap[:, 0, :, :]
        device_type = pred_char.device.type
        loss_context = (
            torch.autocast(device_type=device_type, enabled=False)
            if device_type in {"cuda", "cpu"}
            else nullcontext()
        )
        with loss_context:
            target_char = target_char.float()
            target_affinity = target_affinity.float()
            confidence_mask = confidence_mask.float()
            pred_char = pred_char.float()
            pred_affinity = pred_affinity.float()
            if n_min_neg is None:
                loss = criterion(
                    target_char,
                    target_affinity,
                    pred_char,
                    pred_affinity,
                    confidence_mask,
                    neg_rto,
                )
            else:
                try:
                    loss = criterion(
                        target_char,
                        target_affinity,
                        pred_char,
                        pred_affinity,
                        confidence_mask,
                        neg_rto,
                        n_min_neg,
                    )
                except TypeError:
                    loss = criterion(
                        target_char,
                        target_affinity,
                        pred_char,
                        pred_affinity,
                        confidence_mask,
                        neg_rto,
                    )
        outputs.losses["total"] = loss
        return loss

    def named_backbone_parameters(self):
        for name, parameter in self.encoder.named_parameters():
            yield f"encoder.{name}", parameter

    def named_head_parameters(self):
        for name, parameter in self.decoder.named_parameters():
            yield f"decoder.{name}", parameter

    @staticmethod
    def _encoder_layer_id(name: str) -> int:
        if "embeddings" in name or name.startswith("stem"):
            return 0
        if "downsamples." in name:
            try:
                return int(name.split("downsamples.", 1)[1].split(".", 1)[0]) + 2
            except (IndexError, ValueError):
                return 0
        marker = "stages."
        if marker in name:
            try:
                return int(name.split(marker, 1)[1].split(".", 1)[0]) + 1
            except (IndexError, ValueError):
                return 0
        return 0

    @staticmethod
    def _uses_no_decay(name: str, parameter: torch.nn.Parameter) -> bool:
        if name.endswith(".bias") or parameter.ndim <= 1:
            return True
        lowered = name.lower()
        return "norm" in lowered or "layernorm" in lowered

    def build_parameter_groups(self, config: Any) -> list[dict[str, Any]]:
        base_lr = float(config.train.lr)
        weight_decay = float(config.train.weight_decay)
        backbone_lr = base_lr * float(config.train.get("backbone_lr_scale", 1.0))
        head_lr = base_lr * float(config.train.get("head_lr_scale", 1.0))
        layer_decay = float(config.train.get("layer_decay", 1.0))
        no_decay_on_bias_and_norm = bool(
            config.train.get("no_decay_on_bias_and_norm", True)
        )

        max_layer_id = 4
        grouped: dict[tuple[str, float, float], list[torch.nn.Parameter]] = {}

        def add_param(
            parameter: torch.nn.Parameter,
            *,
            role: str,
            lr: float,
            decay: float,
        ) -> None:
            if not parameter.requires_grad:
                return
            key = (str(role), float(lr), float(decay))
            grouped.setdefault(key, []).append(parameter)

        for name, parameter in self.encoder.named_parameters():
            layer_id = self._encoder_layer_id(name)
            layer_scale = layer_decay ** max(max_layer_id - layer_id, 0)
            decay = (
                0.0
                if no_decay_on_bias_and_norm and self._uses_no_decay(name, parameter)
                else weight_decay
            )
            add_param(
                parameter,
                role="backbone",
                lr=backbone_lr * layer_scale,
                decay=decay,
            )

        for name, parameter in self.decoder.named_parameters():
            decay = (
                0.0
                if no_decay_on_bias_and_norm and self._uses_no_decay(name, parameter)
                else weight_decay
            )
            add_param(parameter, role="head", lr=head_lr, decay=decay)

        return [
            {
                "params": params,
                "lr": lr,
                "weight_decay": decay,
                "phase4_lr_role": role,
            }
            for (role, lr, decay), params in grouped.items()
            if params
        ]

    def set_backbone_trainable(self, trainable: bool) -> None:
        for parameter in self.encoder.parameters():
            parameter.requires_grad = trainable
        self.encoder.train(bool(trainable and self.training))

    def predict_character_boxes(
        self, outputs: ModelOutputs, batch: ModelBatch
    ) -> list[list[CharacterBoxPrediction]]:
        raise NotImplementedError(
            "craft_phase3_convnext exposes heatmaps and grouped word boxes, not "
            "direct character box extraction."
        )

    def load_from_checkpoint(
        self, path: str | Path, map_location: Any = None, strict: bool = True
    ) -> dict[str, Any]:
        checkpoint = load_checkpoint(path, map_location=map_location)
        state = get_model_state(
            checkpoint,
            preferred_keys=("model", "craft_phase4_convnext", "craft_phase3_convnext"),
        )
        self.load_state_dict(state, strict=strict)
        return checkpoint

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        step: int | None = None,
        optimizer_state: dict[str, Any] | None = None,
        scaler_state: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        save_checkpoint(
            path,
            model_state=self.state_dict(),
            step=step,
            optimizer_state=optimizer_state,
            scaler_state=scaler_state,
            model_family=self.model_name,
            family_state_key="craft_phase4_convnext",
            extra=extra,
        )

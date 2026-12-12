"""
I adapted the Mask2Former setup from rba_port.py to load the released RbA weights.
I score unfamiliar pixels and fine-tune only the class and mask heads, as in server25/train.py.
"""
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, load_model as load_weights, save_file
from torch import nn

from config import CHECKPOINTS, PROJECT, SEED


HEADS = ("class_predictor.", "model.transformer_module.decoder.mask_predictor.mask_embedder.")


def pretrained():
    """Match the released single-level RbA checkpoint to the Mask2Former layers."""
    from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation
    from transformers.models.mask2former.modeling_mask2former import (
        Mask2FormerPixelDecoderEncoderMultiscaleDeformableAttention as Attention,
    )

    folder = CHECKPOINTS / "rba/pretrained"
    config = Mask2FormerConfig.from_pretrained(folder, local_files_only=True)
    config.backbone_config.update(dict(embed_dim=128, num_heads=[4, 8, 16, 32],
                                       depths=[2, 2, 18, 2], window_size=12, image_size=384))
    config.update(dict(decoder_layers=2, encoder_layers=6, encoder_feedforward_dim=1024))
    net = Mask2FormerForUniversalSegmentation(config)

    # RbA uses only the deepest feature map for attention.
    pixel = net.model.pixel_level_module.decoder
    pixel.num_feature_levels = 1
    pixel.transformer_feature_strides = [32]
    pixel.level_embed = nn.Parameter(torch.empty(1, 256))
    pixel.input_projections = pixel.input_projections[:1]
    for layer in pixel.encoder.layers:
        layer.self_attn = Attention(256, 8, 1, 4)

    # Three skip connections restore fine details. Mask2Former already provides one.
    pixel.num_fpn_levels = 3
    for i, channels in [(2, 256), (3, 512)]:
        adapter = nn.Sequential(nn.Conv2d(channels, 256, 1, bias=False), nn.GroupNorm(32, 256))
        output = nn.Sequential(nn.Conv2d(256, 256, 3, padding=1, bias=False),
                               nn.GroupNorm(32, 256), nn.ReLU())
        pixel.add_module(f"adapter_{i}", adapter)
        pixel.add_module(f"layer_{i}", output)
    pixel.lateral_convolutions = [pixel.adapter_3, pixel.adapter_2, pixel.adapter_1]
    pixel.output_convolutions = [pixel.layer_3, pixel.layer_2, pixel.layer_1]
    queries = net.model.transformer_module
    queries.num_feature_levels = queries.decoder.num_feature_levels = 1
    queries.level_embed = nn.Embedding(1, 256)
    queries.input_projections = queries.input_projections[:1]
    load_weights(net, str(folder / "model.safetensors"), strict=True)
    return net


def head_path(arm):
    return CHECKPOINTS / "rba" / f"rba{arm}" / "heads.safetensors"


def load_model(arm=None):
    """Load the released weights and optionally replace the two prediction heads."""
    if arm is not None:
        path = head_path(arm)
        if not path.exists():
            server = PROJECT / "results/server25" / f"arm{arm}_seed{SEED}" / "epoch_25"
            if not (server / path.name).exists():
                raise FileNotFoundError(f"Copy {server / path.name} from the server to {path}.")
            path = server / path.name

    model = pretrained()
    if arm is not None:
        weights = load_file(str(path))
        expected = {k for k, _ in model.named_parameters() if k.startswith(HEADS)}
        if set(weights) != expected:
            raise ValueError(f"Incomplete RbA prediction heads in {path}")
        model.load_state_dict(weights, strict=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return model.to(device).eval()


def scores(model, rgb, width, training=False):
    """Combine class and mask scores so unfamiliar pixels score higher."""
    device = next(model.parameters()).device
    # Match the server runs' channels-last layout through padding.
    x = torch.tensor(rgb[None], device=device).permute(0, 3, 1, 2).float() / 255
    mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
    std = x.new_tensor([.229, .224, .225])[None, :, None, None]
    x = (x - mean) / std
    h, w = width * 9 // 16, width
    if x.shape[-2:] != (h, w):
        x = F.interpolate(x, (h, w), mode="area")
    x = F.pad(x, (0, -w % 32, 0, -h % 32))

    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=training):
        output = model(x)
    classes = output.class_queries_logits.float().softmax(-1)[..., :-1]
    masks = F.interpolate(output.masks_queries_logits.float(), x.shape[-2:],
                          mode="bilinear", align_corners=False)
    masks = masks[..., :h, :w].sigmoid()
    known = torch.einsum("bqc,bqhw->bchw", classes, masks)
    if width != 1280:
        known = F.interpolate(known, (720, 1280), mode="bilinear", align_corners=False)
    return -known.tanh().sum(1)


def predictor(arm=None):
    model = load_model(arm)
    width = 640 if arm is None else 1280

    def predict(rgb, split, condition, index):
        with torch.no_grad():
            return scores(model, rgb, width)[0].cpu().numpy()

    return predict


def train(arm, mixed, geometry):
    """Update only the class and mask heads for 25 epochs."""
    from data.dataset import SODDataset
    from data.transforms import transform
    from data.weather import TRAIN_VIEWS, weather_plan
    from training.losses import rba_loss

    path = head_path(arm)
    if path.exists():
        raise FileExistsError(f"Training already saved at {path}")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("RbA training requires a CUDA GPU with BF16 support.")
    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_float32_matmul_precision("highest")
    # Frozen layers stay in eval mode. Gradients only flow through the two heads.
    model = load_model()
    heads = {}
    for name, param in model.named_parameters():
        param.requires_grad_(name.startswith(HEADS))
        if param.requires_grad:
            heads[name] = param
    optimizer = torch.optim.AdamW(heads.values(), lr=1e-4, weight_decay=.01)
    dataset = SODDataset("train", width=1280)
    history = []
    for epoch in range(1, 26):
        plan = weather_plan(SEED, epoch)
        rng = np.random.default_rng(SEED + 1009 * (epoch - 1))
        order = rng.permutation(len(dataset))
        total = 0.0
        for start in range(0, len(order), 8):
            # Fit one native frame in memory and accumulate gradients over eight.
            batch = order[start:start + 8]
            optimizer.zero_grad(set_to_none=True)
            for i in batch:
                condition = TRAIN_VIEWS[plan[i]] if mixed else "original"
                rgb, mask = dataset.pair(int(i), condition)
                rgb, mask = transform(rgb, mask, geometry, SEED, epoch, int(i))
                target = torch.tensor(mask, device="cuda", dtype=torch.long)[None]
                loss = rba_loss(scores(model, rgb, 1280, training=True), target)
                (loss / len(batch)).backward()
                total += loss.item()
            optimizer.step()
        history.append(total / len(order))
        print(f"RbA {arm}, epoch {epoch:02d}, loss {history[-1]:.5f}", flush=True)

    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: p.detach().cpu().contiguous() for k, p in heads.items()}, str(path))
    info = dict(arm=arm, mixed=mixed, geometry=geometry, seed=SEED, epochs=25, loss=history)
    path.with_name("training.json").write_text(json.dumps(info, indent=2), encoding="utf8")

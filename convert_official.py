"""Convert the authors' pretrained VesselTok checkpoint to our format.

The official model (vessel_tok.py, KLAutoEncoder) and ours compute the same thing,
only the parameter names differ. This script renames them and checks that every
weight is used.

Usage:
    python convert_official.py checkpoints/vessel_tok/best_model.pth runs/official
Saves runs/official/best.pt (works with show_slices.py)
"""
import re
import sys
from pathlib import Path

import torch

from vesseltok.model import VesselTok

RULES = [
    (r"^cross_attend_blocks\.0\.", "encoder.cross_attn."),
    (r"^cross_attend_blocks\.1\.", "encoder.cross_ff."),
    (r"^point_embed\.mlp", "encoder.embed.linear"),
    (r"^encoder_self_attn_layers", "encoder.layers"),
    (r"^decoder_self_attn_layers", "decoder.layers"),
    (r"^decoder_cross_attn\.", "decoder.cross_attn."),
    (r"^to_outputs", "decoder.to_logit"),
    (r"^proj", "decoder.proj"),
    (r"^mean_fc", "encoder.to_mean"),
    (r"^logvar_fc", "encoder.to_logvar"),
]


def rename(key):
    key = re.sub(r"^(module\.|_orig_mod\.)+", "", key)      # multi-GPU / compile prefixes
    for old, new in RULES:
        key = re.sub(old, new, key)
    # official PreNorm(fn=...) and FeedForward(net=Sequential) -> our flat names
    return key.replace("fn.net.0", "fc1").replace("fn.net.2", "fc2").replace(".fn.", ".")


src, out = Path(sys.argv[1]), Path(sys.argv[2])
ckpt = torch.load(src, map_location="cpu", weights_only=True)
official = ckpt["model_state_dict"]
print(f"official checkpoint: {len(official)} tensors, epoch {ckpt.get('epoch', '?')}")

state = {rename(k): v for k, v in official.items() if not k.endswith("point_embed.basis")}
model = VesselTok()
missing, unexpected = model.load_state_dict(state, strict=False)
# freqs is a fixed buffer, and decoder.embed is the same module as encoder.embed (shared)
missing = [k for k in missing if not k.endswith(".freqs") and not k.startswith("decoder.embed.")]
assert not missing and not unexpected, f"missing {missing}\nunexpected {unexpected}"

out.mkdir(parents=True, exist_ok=True)
torch.save({"model": model.state_dict(), "epoch": int(ckpt.get("epoch", -2)),
            "val_iou": float("nan"), "source": str(src)}, out / "best.pt")
print(f"all {len(state)} weights loaded -> {out / 'best.pt'}")
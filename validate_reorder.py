"""Checks that the FFN neuron orders found by structure.py leave the model's function
unchanged, and that the check can fail:
1. structure.py's own safetensors reader gives the same values as torch's loader
   (one tensor of each kind);
2. the original model and the reordered one (gate and up rows and down columns in the
   same order, every layer) generate the same greedy tokens; logits compared;
3. a deliberately broken order (gate rows reordered, up and down not) must change them.
Exit 1 if 1 or 2 fails or 3 does not change anything.

    python validate_reorder.py models/Qwen3-0.6B results/structure/ffn_orders.npz
"""

import sys

import numpy as np
import torch
import transformers

import structure as st

PROMPT = "The history of lossless compression begins with"
NEW = 20

path, orders_path = sys.argv[1], sys.argv[2]
print("torch", torch.__version__, "transformers", transformers.__version__)
torch.manual_seed(0)
tok = transformers.AutoTokenizer.from_pretrained(path)
model = transformers.AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16)
model.eval()
orders = np.load(orders_path)
bad = 0

# 1. reader
header, base = st.st_header(f"{path}/model.safetensors")
sd = model.state_dict()
for name in (
    "model.layers.0.mlp.gate_proj.weight",
    "model.layers.5.self_attn.q_proj.weight",
    "model.embed_tokens.weight",
):
    mine = st.to_f32(st.load_bf16(f"{path}/model.safetensors", header, base, name))
    same = np.array_equal(mine, sd[name].float().numpy())
    bad += not same
    print(f"reader {name}: {'equal' if same else 'DIFFERENT'} to torch")


def run():
    ids = tok(PROMPT, return_tensors="pt").input_ids
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=NEW, do_sample=False, output_logits=True, return_dict_in_generate=True)
    return out.sequences[0, ids.shape[1] :].tolist(), torch.stack(out.logits).float()


def apply(which, inverse=False):
    for i, layer in enumerate(model.model.layers):
        p = torch.as_tensor(orders[f"layer{i}"])
        if inverse:
            p = torch.argsort(p)
        mlp = layer.mlp
        with torch.no_grad():
            if "gate" in which:
                mlp.gate_proj.weight.copy_(mlp.gate_proj.weight[p])
            if "up" in which:
                mlp.up_proj.weight.copy_(mlp.up_proj.weight[p])
            if "down" in which:
                mlp.down_proj.weight.copy_(mlp.down_proj.weight[:, p])


tokens0, logits0 = run()
print("original tokens:", tokens0, repr(tok.decode(tokens0)))

apply(("gate", "up", "down"))
tokens1, logits1 = run()
d1 = float((logits1 - logits0).abs().max())
same = tokens1 == tokens0
bad += not same
print(f"reordered: tokens {'identical' if same else 'DIFFERENT'}; max |logit difference| {d1}")
apply(("gate", "up", "down"), inverse=True)
restored = run()[0] == tokens0
bad += not restored
print(f"order undone: tokens {'identical' if restored else 'DIFFERENT'}")

apply(("gate",))
tokens2, logits2 = run()
d2 = float((logits2 - logits0).abs().max())
changed = tokens2 != tokens0
bad += not changed
print(f"broken order (gate only): tokens {'changed' if changed else 'UNCHANGED'}; max |logit difference| {d2}")
print("PASS" if not bad else "FAIL")
sys.exit(1 if bad else 0)

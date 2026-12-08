"""MTP step 3 prep: prove HF MtpModel.from_pretrained maps the 31 real Qwen4 `mtp.*` checkpoint names
(tilde manifest, rev e45bb95) onto MtpLayerHC byte-exactly, with shared_head/embed tied to the main model.
Usage: python3 scripts/qwen4_mtp_hf_mapping_check.py <transformers-main-src> <manifest.json> <new-empty-dir>
"""
import sys, os, json, re, torch
TF, MAN, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, TF)
os.environ["USE_HUB_KERNELS"] = "NO"
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM
from transformers.modeling_layers import MtpModel
from safetensors.torch import save_file, load_file
cfg = Qwen4MoeTextConfig(vocab_size=int(os.environ.get("MAP_VOCAB", "512")), hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=1,
    head_dim=32, linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
    moe_intermediate_size=32, shared_expert_intermediate_size=32, num_experts=8, num_experts_per_tok=2, hc_count=4,
    hc_lowrank=16, ple_layer_ids=[1, 2], ple_embed_dim=64, ngram_vocab_size_base=257, make_ngram_vocab_size_divisible_by=8,
    indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=32, indexer_budget=8, indexer_compress_ratio=4,
    max_position_embeddings=1024, num_mtp_layers=1, eos_token_id=2, pad_token_id=0)
cfg._attn_implementation = "eager"
torch.manual_seed(0)
main = Qwen4MoeForCausalLM(cfg).eval()
main.save_pretrained(OUT, safe_serialization=True)
probe = MtpModel(main, 1)
msd = probe.state_dict()
own = {k: v for k, v in msd.items() if not re.search(r"embed_tokens|lm_head", k)}
def guess(n):
    n = n[len("mtp."):]
    for a, b in [("fc_embedding.", "layers.0.e_proj."), ("fc_hidden.", "layers.0.h_proj."),
                 ("pre_fc_norm_embedding.", "layers.0.enorm."), ("pre_fc_norm_hidden.", "layers.0.hnorm."),
                 ("hyper_connection_mixer.", "layers.0.hyper_connection_mixer.")]:
        if n.startswith(a): return b + n[len(a):]
    m = re.match(r"layers\.(\d+)\.(.*)", n)
    return f"layers.{m.group(1)}.mtp_block.{m.group(2)}"
names = [r["name"] for r in json.load(open(MAN))["rows"]]
gen = torch.Generator().manual_seed(1)
ck, g2n = {}, {}
for n in names:
    g = guess(n)
    if g not in own:
        print("NO_MODEL_PARAM_FOR", n, "->", g); continue
    ck[n] = torch.randn(own[g].shape, generator=gen).to(own[g].dtype) * 0.02
    g2n[g] = n
print("model own params:", len(own), "manifest:", len(names), "guessed-matched:", len(g2n))
print("model params not covered by manifest:", sorted(set(own) - set(g2n)))
# add mtp tensors as an extra shard + index
save_file(ck, os.path.join(OUT, "model-mtp.safetensors"), metadata={"format": "pt"})
os.rename(os.path.join(OUT, "model.safetensors"), os.path.join(OUT, "model-base.safetensors"))
base = load_file(os.path.join(OUT, "model-base.safetensors"))
wm = {k: "model-base.safetensors" for k in base}; wm.update({k: "model-mtp.safetensors" for k in ck})
json.dump({"metadata": {"total_size": 0}, "weight_map": wm}, open(os.path.join(OUT, "model.safetensors.index.json"), "w"))
main.config.name_or_path = OUT; main.config.dtype = torch.float32
mtp = MtpModel.from_pretrained(main)
loaded = mtp.state_dict()
bad = [n for g, n in g2n.items() if not torch.equal(loaded[g], ck[n])]
print("MTP_LOAD_OK; byte-equal after load:", len(g2n) - len(bad), "/", len(g2n), "mismatch:", bad[:5])
sh = [k for k in loaded if "shared_head" in k]
print("shared_head keys:", sh, "tied to main lm_head:", [loaded[k].data_ptr() == main.lm_head.weight.data_ptr() for k in sh])
print("embed tied:", [ (k, loaded[k].data_ptr() == main.model.embed_tokens.weight.data_ptr()) for k in loaded if "embed_tokens" in k])
main2 = Qwen4MoeForCausalLM.from_pretrained(OUT, dtype=torch.float32, attn_implementation="eager", use_kernels=False)
print("main reload ok; mtp keys reaching main:", sum("mtp" in k for k in main2.state_dict()))
_ = (mtp.state_dict()[k].data_ptr() == main.state_dict()[k2].data_ptr() for k, k2 in [])

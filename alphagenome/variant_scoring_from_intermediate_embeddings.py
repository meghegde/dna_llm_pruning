from alphagenome_pytorch import AlphaGenome
from alphagenome_pytorch.utils.sequence import sequence_to_onehot_tensor
import pyfaidx
import torch

WINDOW = 131_072

model = AlphaGenome.from_pretrained("model_all_folds.safetensors").eval()
layer_name = "encoder.down_blocks.1"

captured = {}
def hook(module, inputs, output):
    captured["x"] = (output[0] if isinstance(output, tuple) else output).detach().cpu()
dict(model.named_modules())[layer_name].register_forward_hook(hook)
# The hook fires on every forward call and overwrites captured["x"]

def make_ref_alt(genome, chrom, pos, ref, alt):
    """pos is 1-based (VCF). Returns (ref_seq, alt_seq, variant_index_in_window). SNVs only."""
    start = (pos - 1) - WINDOW // 2                 # 0-based window start
    ref_seq = str(genome[chrom][start:start + WINDOW]).upper()
    assert len(ref_seq) == WINDOW, "variant too close to chromosome edge"
    i = WINDOW // 2
    assert ref_seq[i] == ref.upper(), f"ref mismatch: genome has {ref_seq[i]}, VCF says {ref}"
    alt_seq = ref_seq[:i] + alt.upper() + ref_seq[i + 1:]
    return ref_seq, alt_seq, i

def to_positions_first(emb, channels_first):
    """Return (B, positions, C) plus bp-per-position."""
    if channels_first:
        emb = emb.transpose(1, 2)
    res = WINDOW // emb.shape[1]
    return emb, res

@torch.no_grad()
def score_variant(genome, chrom, pos, ref, alt, channels_first, flank_bp=256):
    ref_seq, alt_seq, i = make_ref_alt(genome, chrom, pos, ref, alt)
    x = torch.stack([sequence_to_onehot_tensor(ref_seq),
                     sequence_to_onehot_tensor(alt_seq)])
    org = torch.tensor([0, 0], dtype=torch.long)

    outputs = model(x, org)
    # captured["x"] stores the intermediate embeddings from the specified layer
    emb, res = to_positions_first(captured["x"], channels_first) # (2, P, C)
    e_ref, e_alt = emb[0], emb[1]

    print(f"captured['x'] shape: {captured['x'].shape}") # torch.Size([2, 1024, 32768]) - index 0: ref, index 1: alt
    print(f"emb shape: {emb.shape}, res: {res}") # emb shape: torch.Size([2, 32768, 1024]) (batch, positions, channels), res: 4 (bp per position (131072 / 32768 = 4))

    b = i // res
    n = max(1, flank_bp // res)
    sl = slice(b - n, b + n + 1)
    r, a = e_ref[sl], e_alt[sl]

    return {
        "resolution_bp": res,
        "l2_local": (a - r).norm(dim=-1).mean().item(),
        "cosine_local": (1 - torch.nn.functional.cosine_similarity(a, r, dim=-1)).mean().item(),
        "l2_global": (e_alt - e_ref).norm(dim=-1).mean().item(),
        "delta": (a - r).mean(dim=0),
    }, outputs

with pyfaidx.Fasta("hg38.fa") as genome:
    scores, outputs = score_variant(genome, "chr1", 1_065_000, "G", "A", channels_first=True) # channels_first=True for encoder.down_blocks.*
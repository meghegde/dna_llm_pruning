from alphagenome_pytorch import AlphaGenome
from alphagenome_pytorch.utils.sequence import sequence_to_onehot_tensor
import pyfaidx
import torch

model = AlphaGenome.from_pretrained("model_all_folds.safetensors")

with pyfaidx.Fasta("hg38.fa") as genome:
    sequence = str(genome["chr1"][1_000_000:1_131_072])

dna_onehot = sequence_to_onehot_tensor(sequence).unsqueeze(0)

organism_index = torch.tensor([0], dtype=torch.long)

## Embeddings from final layer
with torch.no_grad():
    emb = model.encode(dna_onehot, organism_index=organism_index, resolutions=(128,)) # resolutions=(128,) is computationally cheaper

emb_128 = emb["embeddings_128bp"]   # (B, 1024, 3072) for 131,072 bp input
print(emb_128)
# Without resolutions=(128,) you also get:
# emb["embeddings_1bp"]    (B, 131072, 1536)
# emb["embeddings_pair"]   (B, 64, 64, 128)

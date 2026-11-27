# Source: https://huggingface.co/gtca/alphagenome_pytorch

from alphagenome_pytorch import AlphaGenome
from alphagenome_pytorch.utils.sequence import sequence_to_onehot_tensor
import pyfaidx
import torch

model = AlphaGenome.from_pretrained("model_all_folds.safetensors")

with pyfaidx.Fasta("hg38.fa") as genome:
    sequence = str(genome["chr1"][1_000_000:1_131_072])

dna_onehot = sequence_to_onehot_tensor(sequence).unsqueeze(0)

# preds = model.predict(dna_onehot, organism_index=0)  # 0=human, 1=mouse

# # Access predictions by head name and resolution:
# # - preds['atac'][1]: 1bp resolution, shape (batch, 131072, 256)
# # - preds['atac'][128]: 128bp resolution, shape (batch, 1024, 256)

# print(preds['atac'][1])

## Outputs from prediction heads
organism_index = torch.tensor([0], dtype=torch.long)
with torch.no_grad():
    outputs = model(dna_onehot, organism_index)

# print(f"\nAvailable output types: {list(outputs.keys())}")

print(outputs['atac'].keys()) # [1, 128] for 1bp and 128bp resolution outputs

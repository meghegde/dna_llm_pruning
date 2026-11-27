from alphagenome_pytorch import AlphaGenome
from alphagenome_pytorch.utils.sequence import sequence_to_onehot_tensor
import pyfaidx
import torch

model = AlphaGenome.from_pretrained("model_all_folds.safetensors")

# ## Print module names and types
# for name, mod in model.named_modules():
#     if name.count(".") <= 2:      # keep it readable
#         print(name, type(mod).__name__)

with pyfaidx.Fasta("hg38.fa") as genome:
    sequence = str(genome["chr1"][1_000_000:1_131_072])

dna_onehot = sequence_to_onehot_tensor(sequence).unsqueeze(0)

organism_index = torch.tensor([0], dtype=torch.long)

## Function to make a hook
def make_hook(key):
    def hook(module, inputs, output):
        # some blocks return tuples; take the tensor
        captured[key] = (output[0] if isinstance(output, tuple) else output).detach().cpu()
    return hook

# ## Single layer
# # Register a hook on the desired layer
# layer_name = "encoder.down_blocks.1"

# captured = {}

# handle = dict(model.named_modules())[layer_name].register_forward_hook(make_hook(layer_name))

# with torch.no_grad():
#     outputs = model(dna_onehot, organism_index)

# print(type(outputs))
# handle.remove()
# print(captured[layer_name].shape) 
# # torch.Size([1, 1024, 32768]) -> [batch, channels, positions]
# # 131,072 / 32,768 = 4, so this is an early encoder stage at about 4 bp resolution
# print(captured)

## Multiple layers at once
layers = ["encoder.down_blocks.1", "encoder.down_blocks.4"]
captured = {}
handles = [dict(model.named_modules())[n].register_forward_hook(make_hook(n)) for n in layers]

with torch.no_grad():
    outputs = model(dna_onehot, organism_index)

for h in handles:
    h.remove()

for n in layers:
    print(n, captured[n].shape)
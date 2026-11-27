import torch
from alphagenome_pytorch.model import AlphaGenome
from alphagenome_pytorch.config import DtypePolicy
from alphagenome_pytorch.variant_scoring import (
    VariantScoringModel, Variant, Interval,
    CenterMaskScorer, OutputType, AggregationType,
    get_recommended_scorers,
)

TORCH_WEIGHTS_PATH = 'model_all_folds.safetensors'

# Initialize model in float32 (production use)
model = AlphaGenome(num_organisms=2, dtype_policy=DtypePolicy.full_float32())
checkpoint = torch.load(TORCH_WEIGHTS_PATH, map_location='cpu')
model.load_state_dict(checkpoint['state_dict'])

model.eval()
model.to('neuron')  # Move model to Neuron device
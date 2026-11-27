from alphagenome_pytorch import AlphaGenome
from alphagenome_pytorch.utils.sequence import sequence_to_onehot_tensor
import pyfaidx
import torch

with pyfaidx.Fasta("hg38.fa") as genome:
    pos = 1_065_000
    print(genome["chr1"][pos - 1].seq)       # base at 1-based pos
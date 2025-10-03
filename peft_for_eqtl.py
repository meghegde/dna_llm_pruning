import os
os.environ["HF_DATASETS_CACHE"] = "/workspace/raid/hf_datasets"

import transformers
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import Trainer, TrainingArguments
import torch
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from typing import Any, Tuple, Union
import evaluate
import time
from peft import get_peft_model, LoraConfig, TaskType
from evaluate import load
from sklearn.metrics import roc_auc_score
from scipy.special import softmax, expit
from sklearn.metrics import confusion_matrix

# Empty cache
torch.cuda.empty_cache()
# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Set random seed
transformers.set_seed(42)

# Constants
MAX_LEN = 512
LAYER_INDEX = 7
TASK_NAME = "variant_effect_causal_eqtl"
#MODEL_PATH = 'InstaDeepAI/nucleotide-transformer-500m-human-ref'
MODEL_PATH = 'InstaDeepAI/nucleotide-transformer-500m-human-ref_minus_'+str(LAYER_INDEX)
HF_TOKEN = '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'

# MODEL_NAME = 'NT'
MODEL_NAME = 'NT_minus_'+str(LAYER_INDEX)
# MODEL_NAME = 'NT_original'
NUM_EPOCHS = 50
DATASET_NAME = 'eQTL'

# Load tokeniser
tokeniser = AutoTokenizer.from_pretrained(MODEL_PATH) #, trust_remote_code=True) #, token=HF_TOKEN)
# Tokenise training sequences
def tokenise(seq):
    return tokeniser(seq, padding=True, truncation=True, max_length=MAX_LEN, return_tensors='pt')

# Load dataset
dataset = load_dataset(
    "InstaDeepAI/genomics-long-range-benchmark",
    task_name=TASK_NAME,
    sequence_length=MAX_LEN,
    trust_remote_code=True,
    split='train',
)

df = pd.DataFrame.from_dict(dataset)
seqs = df['alt_forward_sequence'].to_list()
labels = df['label'].to_list()

train_seqs, val_seqs, train_labels, val_labels = train_test_split(seqs, labels, test_size=.2, shuffle=True, random_state=42)

train_encodings = tokeniser(train_seqs, padding=True, truncation=True, max_length=MAX_LEN, return_tensors='pt')
val_encodings = tokeniser(val_seqs, padding=True, truncation=True, max_length=MAX_LEN, return_tensors='pt')

print(len(train_encodings))
print(len(val_encodings))

print(len(train_labels))
print(len(val_labels))

# Adapted from https://huggingface.co/transformers/v3.2.0/custom_datasets.html
class VarDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        # item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item = {key: val[idx].clone().detach() for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

train_dataset = VarDataset(train_encodings, train_labels)
val_dataset = VarDataset(val_encodings, val_labels)

# Check data looks correct
train_item_0 = train_dataset.__getitem__(0)
print(train_item_0.keys())
print(train_item_0.values())
print(train_dataset.__len__())
print(val_dataset.__len__())

# Initialise parameter-efficient fine-tuning (peft) config
# As per GitHub repo
peft_config = LoraConfig(
    task_type=TaskType.SEQ_CLS, inference_mode=False, r=1, lora_alpha=32, lora_dropout=0.1, target_modules= ["query", "value"],
)

# Define model and load pre-trained weights
pretrained_model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_PATH,
        cache_dir='models',
        num_labels=2,
        trust_remote_code=True,
        ignore_mismatched_sizes=True,
    )
pretrained_model.to(device)

# Wrap base model to use peft
peft_model = get_peft_model(pretrained_model, peft_config)
peft_model.print_trainable_parameters()
peft_model.to(device)

# Training arguments
odir = MODEL_NAME+'_'+DATASET_NAME+'_'+str(NUM_EPOCHS)+'_epochs'
training_args = TrainingArguments(
    output_dir=odir,          # output directory
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=8,  # batch size per device during training
    per_device_eval_batch_size=8,   # batch size for evaluation
    gradient_accumulation_steps=32,
    warmup_steps=500,                # number of warmup steps for learning rate scheduler
    weight_decay=0.01,               # strength of weight decay
    logging_dir='./logs',            # directory for storing logs
    logging_steps=10,
    fp16=True,
    report_to=["tensorboard"],        # Logs to tensorboard or wandb
    evaluation_strategy="epoch",  # run eval at end of each epoch
    save_strategy="epoch",         # (optional) also save checkpoints per epoch
    load_best_model_at_end=True,  # (optional) useful for final best model
    metric_for_best_model="accuracy",  # (optional) picks the best checkpoint
)

# Load metric
accuracy_metric = evaluate.load('accuracy')

# from: https://discuss.huggingface.co/t/cuda-out-of-memory-when-using-trainer-with-compute-metrics/2941/13
def preprocess_logits_for_metrics(logits: Union[torch.Tensor, Tuple[torch.Tensor, Any]], _):
    if isinstance(logits, tuple):  # Unpack logits if it's a tuple
        logits = logits[0]

    if logits.ndim == 3:
        # Reshape logits to 2D if needed
        logits = logits.reshape(-1, logits.shape[-1])

    return torch.argmax(logits, dim=-1)

accuracy = load("accuracy")
precision = load("precision")
recall = load("recall")
f1 = load("f1")

def compute_metrics(eval_pred):
    logits, labels = eval_pred

    if logits.ndim == 1:
        probabilities = expit(logits)  # sigmoid to get probability for class 1
        preds = (probabilities >= 0.5).astype(int)
    else:
        # standard multi-class case
        preds = np.argmax(logits, axis=-1)
        probabilities = softmax(logits, axis=-1)[:, 1]

    auroc = roc_auc_score(labels, probabilities)

    return {
        "accuracy": accuracy.compute(predictions=preds, references=labels)["accuracy"],
        "precision": precision.compute(predictions=preds, references=labels, average="weighted")["precision"],
        "recall": recall.compute(predictions=preds, references=labels, average="weighted")["recall"],
        "f1": f1.compute(predictions=preds, references=labels, average="weighted")["f1"],
        "auroc": auroc,
    }

# Create trainer instance
trainer = Trainer(
    model=peft_model,
    args=training_args,
    preprocess_logits_for_metrics=preprocess_logits_for_metrics,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics
)

train_start = time.time()
trainer.train()
train_end = time.time()
train_length = train_end - train_start
print('Training time: ', train_length)

# Save trained model
trainer.save_model(odir)

# Save logs
log_file = odir+'.txt'
history = trainer.state.log_history
logSave = open(log_file, 'w')
logSave.write(str(history))
logSave.close()


# Layer-wise pruning
# Layer 23
# {'train_runtime': 26200.859, 'train_samples_per_second': 13.597, 'train_steps_per_second': 0.027, 'train_loss': 0.6059413319869007, 'epoch': 4.97}
# Training time:  26201.042724609375
# Layer 22
# {'train_runtime': 26221.6196, 'train_samples_per_second': 13.586, 'train_steps_per_second': 0.027, 'train_loss': 0.6057748911192091, 'epoch': 4.97}
# Training time:  26221.789217472076
# Layer 21
# {'train_runtime': 26202.7868, 'train_samples_per_second': 13.596, 'train_steps_per_second': 0.027, 'train_loss': 0.6052790645215151, 'epoch': 4.97}
# Training time:  26202.939858198166
# Layer 20
# {'train_runtime': 26188.6787, 'train_samples_per_second': 13.603, 'train_steps_per_second': 0.027, 'train_loss': 0.6055173335315512, 'epoch': 4.97}
# Training time:  26188.84727191925
# Layer 19
# {'train_runtime': 26205.017, 'train_samples_per_second': 13.594, 'train_steps_per_second': 0.027, 'train_loss': 0.6061985235420062, 'epoch': 4.97}
# Training time:  26205.176357269287
# Layer 18
# {'train_runtime': 26205.0635, 'train_samples_per_second': 13.594, 'train_steps_per_second': 0.027, 'train_loss': 0.605582649244679, 'epoch': 4.97}
# Training time:  26205.230361938477
# Layer 17
# {'train_runtime': 26158.9103, 'train_samples_per_second': 13.618, 'train_steps_per_second': 0.027, 'train_loss': 0.6081601877006696, 'epoch': 4.97}
# Training time:  26159.08336853981
# Layer 16
# {'train_runtime': 26221.5734, 'train_samples_per_second': 13.586, 'train_steps_per_second': 0.027, 'train_loss': 0.6079412803375464, 'epoch': 4.97}
# Training time:  26221.75839161873
# Layer 15
# {'train_runtime': 26169.0119, 'train_samples_per_second': 13.613, 'train_steps_per_second': 0.027, 'train_loss': 0.608536250299687, 'epoch': 4.97}
# Training time:  26169.19548869133
# Layer 14
# {'train_runtime': 26177.3633, 'train_samples_per_second': 13.609, 'train_steps_per_second': 0.027, 'train_loss': 0.6057081177937899, 'epoch': 4.97}
# Training time:  26177.54864549637
# Layer 13
# {'train_runtime': 26198.7715, 'train_samples_per_second': 13.598, 'train_steps_per_second': 0.027, 'train_loss': 0.6069878262581585, 'epoch': 4.97}
# Training time:  26198.957190275192
# Layer 12
# {'train_runtime': 26210.1701, 'train_samples_per_second': 13.592, 'train_steps_per_second': 0.027, 'train_loss': 0.6084395960938158, 'epoch': 4.97}
# Training time:  26210.34188771248
# Layer 11
# {'train_runtime': 26201.8125, 'train_samples_per_second': 13.596, 'train_steps_per_second': 0.027, 'train_loss': 0.6079770606198757, 'epoch': 4.97}
# Training time:  26201.97367620468
# Layer 10
# {'train_runtime': 26175.3464, 'train_samples_per_second': 13.61, 'train_steps_per_second': 0.027, 'train_loss': 0.6048804317446921, 'epoch': 4.97}
# Training time:  26175.51787877083
# Layer 9
# {'train_runtime': 26206.5683, 'train_samples_per_second': 13.594, 'train_steps_per_second': 0.027, 'train_loss': 0.602930382858935, 'epoch': 4.97}
# Training time:  26206.737594366074
# Layer 8
# {'train_runtime': 26205.0076, 'train_samples_per_second': 13.594, 'train_steps_per_second': 0.027, 'train_loss': 0.6027622860970256, 'epoch': 4.97}
# Training time:  26205.185322999954


# Original model - no layers removed
# {'train_runtime': 27094.6191, 'train_samples_per_second': 13.148, 'train_steps_per_second': 0.026, 'train_loss': 0.6075571753138261, 'epoch': 4.97}
# Training time:  27094.792679786682

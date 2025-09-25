import os
os.environ["HF_DATASETS_CACHE"] = "/workspace/raid/hf_datasets"

import transformers
import torch
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
    EvalPrediction,
)
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from scipy.special import softmax
from sklearn.metrics import classification_report, confusion_matrix

# Set random seed
transformers.set_seed(42)

# Constants
MAX_LEN = 512
TASK_NAME = "variant_effect_causal_eqtl"
LAYER_REMOVED = 7
MODEL_NAME = f'NT_minus_{LAYER_REMOVED}_eQTL_5_epochs'
# MODEL_NAME = 'NT_original_eQTL_5_epochs'
TOKENISER_NAME = 'InstaDeepAI/nucleotide-transformer-500m-human-ref'

# Load dataset
dataset = load_dataset(
    "InstaDeepAI/genomics-long-range-benchmark",
    task_name=TASK_NAME,
    sequence_length=MAX_LEN,
    trust_remote_code=True,
    split='test'
)

# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(TOKENISER_NAME, trust_remote_code=True)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, trust_remote_code=True, num_labels=2, ignore_mismatched_sizes=True)

# Preprocess the dataset
def preprocess_function(examples):
    return tokenizer(
        examples["alt_forward_sequence"],
        padding="max_length",
        truncation=True,
        max_length=MAX_LEN,
    )

encoded_dataset = dataset.map(preprocess_function, batched=True)
encoded_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

def compute_metrics(pred):
    labels = pred.label_ids
    # Handle output as tuple (logits,) or ModelOutput
    logits = pred.predictions[0] if isinstance(pred.predictions, tuple) else pred.predictions
    preds = logits.argmax(-1)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="macro")
    probabilities = softmax(logits, axis=-1)[:, 1] # probability for class 1
    auroc = roc_auc_score(labels, probabilities)  # using sklearn
    cm = confusion_matrix(labels, preds)
    return {"accuracy": acc, "auroc": auroc, "f1": f1, "cm": cm}

# TrainingArguments for evaluation only
training_args = TrainingArguments(
    output_dir="./results",
    per_device_eval_batch_size=24,
    do_train=False,
    do_eval=True,
    logging_dir="./logs",
    report_to=["tensorboard"],  # Set tensorboard for login
)

# Data collator
data_collator = DataCollatorWithPadding(tokenizer)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    eval_dataset=encoded_dataset,
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

# Evaluate
eval_results = trainer.evaluate()
print(eval_results)

# Layer-wise pruning
# Layer 23
# {'eval_loss': 0.6363863945007324, 'eval_accuracy': 0.6489505754908599, 'eval_auroc': 0.7053298029945354, 'eval_f1': 0.6426905363028075, 'eval_cm': array([[3462,  844],
#       [2267, 2289]]), 'eval_runtime': 514.8837, 'eval_samples_per_second': 17.212, 'eval_steps_per_second': 0.359}
# Layer 22
# {'eval_loss': 0.6334248781204224, 'eval_accuracy': 0.6433085082374181, 'eval_auroc': 0.7082356346189056, 'eval_f1': 0.6361972725609089, 'eval_cm': array([[3470,  836],
#       [2325, 2231]]), 'eval_runtime': 487.4301, 'eval_samples_per_second': 18.181, 'eval_steps_per_second': 0.38}
# Layer 21
# {'eval_loss': 0.6391739249229431, 'eval_accuracy': 0.6433085082374181, 'eval_auroc': 0.7030428884782939, 'eval_f1': 0.6358894143885618, 'eval_cm': array([[3483,  823],
#       [2338, 2218]]), 'eval_runtime': 487.9074, 'eval_samples_per_second': 18.163, 'eval_steps_per_second': 0.379}
# Layer 20
# {'eval_loss': 0.6376274228096008, 'eval_accuracy': 0.6426314601670052, 'eval_auroc': 0.7055170277135402, 'eval_f1': 0.6356699464430309, 'eval_cm': array([[3460,  846],
#       [2321, 2235]]), 'eval_runtime': 491.2837, 'eval_samples_per_second': 18.038, 'eval_steps_per_second': 0.377}
# Layer 19
# {'eval_loss': 0.6379442811012268, 'eval_accuracy': 0.6409388399909727, 'eval_auroc': 0.704273382547659, 'eval_f1': 0.6336738742235722, 'eval_cm': array([[3464,  842],
#       [2340, 2216]]), 'eval_runtime': 494.9304, 'eval_samples_per_second': 17.906, 'eval_steps_per_second': 0.374}
# Layer 18
# {'eval_loss': 0.6344175338745117, 'eval_accuracy': 0.6462423832092079, 'eval_auroc': 0.7106000794367008, 'eval_f1': 0.6393970095323072, 'eval_cm': array([[3474,  832],
#       [2303, 2253]]), 'eval_runtime': 492.117, 'eval_samples_per_second': 18.008, 'eval_steps_per_second': 0.376}
# Layer 17
# {'eval_loss': 0.6300632953643799, 'eval_accuracy': 0.6469194312796208, 'eval_auroc': 0.709062063796479, 'eval_f1': 0.6402233285188295, 'eval_cm': array([[3471,  835],
#       [2294, 2262]]), 'eval_runtime': 490.9788, 'eval_samples_per_second': 18.05, 'eval_steps_per_second': 0.377}
# Layer 16
# {'eval_loss': 0.6305027008056641, 'eval_accuracy': 0.6561724215752652, 'eval_auroc': 0.7113521896269859, 'eval_f1': 0.6504590243109651, 'eval_cm': array([[3474,  832],
#       [2215, 2341]]), 'eval_runtime': 495.9871, 'eval_samples_per_second': 17.867, 'eval_steps_per_second': 0.373}
# Layer 15
# {'eval_loss': 0.6297954320907593, 'eval_accuracy': 0.6524486571879937, 'eval_auroc': 0.7106616041401692, 'eval_f1': 0.646579710084878, 'eval_cm': array([[3462,  844],
#       [2236, 2320]]), 'eval_runtime': 496.66, 'eval_samples_per_second': 17.843, 'eval_steps_per_second': 0.372}
# Layer 14
# {'eval_loss': 0.6466087102890015, 'eval_accuracy': 0.6459038591740014, 'eval_auroc': 0.696862688687651, 'eval_f1': 0.6400725007396846, 'eval_cm': array([[3426,  880],
#       [2258, 2298]]), 'eval_runtime': 497.712, 'eval_samples_per_second': 17.805, 'eval_steps_per_second': 0.372}
# Layer 13
# {'eval_loss': 0.6370177865028381, 'eval_accuracy': 0.6529000225682691, 'eval_auroc': 0.7039531176662248, 'eval_f1': 0.6481843198184134, 'eval_cm': array([[3406,  900],
#       [2176, 2380]]), 'eval_runtime': 486.8355, 'eval_samples_per_second': 18.203, 'eval_steps_per_second': 0.38}
# Layer 12
# {'eval_loss': 0.6510493159294128, 'eval_accuracy': 0.6463552245542767, 'eval_auroc': 0.6910777354178806, 'eval_f1': 0.6410836751201527, 'eval_cm': array([[3401,  905],
#       [2229, 2327]]), 'eval_runtime': 524.3473, 'eval_samples_per_second': 16.901, 'eval_steps_per_second': 0.353}
# Layer 11
# {'eval_loss': 0.6305589079856873, 'eval_accuracy': 0.6533513879485443, 'eval_auroc': 0.7126674267116917, 'eval_f1': 0.6473507820882184, 'eval_cm': array([[3473,  833],
#       [2239, 2317]]), 'eval_runtime': 491.1902, 'eval_samples_per_second': 18.042, 'eval_steps_per_second': 0.377} 
# Layer 10
# {'eval_loss': 0.641037106513977, 'eval_accuracy': 0.645452493793726, 'eval_auroc': 0.7050601545427149, 'eval_f1': 0.6390750895429215, 'eval_cm': array([[3449,  857],
#       [2285, 2271]]), 'eval_runtime': 491.6369, 'eval_samples_per_second': 18.025, 'eval_steps_per_second': 0.376}
# Layer 9
# {'eval_loss': 0.6677791476249695, 'eval_accuracy': 0.6280749266531257, 'eval_auroc': 0.6855787930107121, 'eval_f1': 0.6204012702488207, 'eval_cm': array([[3413,  893],
#       [2403, 2153]]), 'eval_runtime': 490.9851, 'eval_samples_per_second': 18.049, 'eval_steps_per_second': 0.377} 
# Layer 8
# {'eval_loss': 0.6382061839103699, 'eval_accuracy': 0.6472579553148273, 'eval_auroc': 0.7116717408830279, 'eval_f1': 0.640824978093686, 'eval_cm': array([[3461,  845],
#       [2281, 2275]]), 'eval_runtime': 489.5918, 'eval_samples_per_second': 18.101, 'eval_steps_per_second': 0.378}


# Original model - no layers removed
# {'eval_loss': 0.6320688724517822, 'eval_accuracy': 0.6475964793500338, 'eval_auroc': 0.7070074343454444, 'eval_f1': 0.6419281321351746, 'eval_cm': array([[3427,  879],
#       [2244, 2312]]), 'eval_runtime': 509.6005, 'eval_samples_per_second': 17.39, 'eval_steps_per_second': 0.363}



# dna_llm_pruning
No human reference genome data auto-downloaded? Get it here:
```
wget -O - http://hgdownload.cse.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz | gunzip -c > data/GRCh38.fa
```

## Installation
``` 
conda create -n dnallm python=3.11

conda activate dnallm
conda install pytorch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 pytorch-cuda=12.1 -c pytorch -c nvidia

pip install sympy==1.13.1 transformers==4.49 huggingface_hub==0.31 datasets==3.3.2 datasets==3.3.2 
    scikit-learn==1.7 scipy==1.16 pyfaidx==0.8 evaluate==0.4.5
    #pyyaml==6.0 filelock==3.13.1 \
    #requests==2.32.4 regex==2024.11.6 evaluate==0.4.5 pyfaidx==0.8.2
    # pyarrow==19.0.0 peft==0.17 accelerate==1.10 safetensors==0.5.3 tqdm==4.67 numpy==2.0.1 pandas==2.3.1
    
```

If you need to edit the huggingface cache default path run:
```
export HF_DATASETS_CACHE=/<your folder>/hf_datasets
source ~/.bashrc
```
and create the folder with ```mkdir -p /<your folder>/hf_datasets```.
You might additionally need to create the download folder into the cache directory since this repository overrode the 
Hugging Face's DownloadManager and it is not automatically creating the folder.  
```
mkdir -p /<your folder>/hf_datasets/downloads/
```

## Train a model

Run ```make_student.py``` and choose which layer you want to remove to configure an student model. Then, train the 
student model using LoRa with ```peft_for_eqtl.py```. 
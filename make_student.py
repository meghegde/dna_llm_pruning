
from transformers import EsmForMaskedLM, EsmModel, AutoModelForMaskedLM, AutoConfig, AutoTokenizer
from utils.custom_esm_modeling import CustomEsmForMaskedLM
import torch
import copy

def make_student(teacher_name, layer_to_remove):
    #teacher = AutoModelForMaskedLM.from_pretrained(teacher_name, trust_remote_code=True)
    #config = AutoConfig.from_pretrained(teacher_name, trust_remote_code=True)
    #tokeniser = AutoTokenizer.from_pretrained(teacher_name, trust_remote_code=True)

    teacher = CustomEsmForMaskedLM.from_pretrained(teacher_name)
    tokeniser = AutoTokenizer.from_pretrained(teacher_name)
    config = AutoConfig.from_pretrained(teacher_name)

    # Access base transformer backbone
    backbone: EsmModel = teacher.esm   # This is the "ESMTransformer"

    print(type(teacher))                 # Custom model class
    print(teacher.base_model.encoder)    # May have custom encoder block
    num_encoder_layers = len(teacher.base_model.encoder.layer)  # Number of encoder layers
    print(num_encoder_layers)  # 24

    student = copy.deepcopy(teacher)  # Make copy of teacher model
    print(config.hidden_size)  # 1280
    print(config.intermediate_size)  # 512

    keep_layers = list(range(num_encoder_layers))
    keep_layers.remove(layer_to_remove)

    # Drop other layers manually
    student.base_model.encoder.layer = torch.nn.ModuleList([
        teacher.base_model.encoder.layer[i] for i in keep_layers
    ])

    # Update config
    config.num_hidden_layers = len(keep_layers)
    print(config.num_hidden_layers) # 23
    print(config.hidden_size) # 1280
    print(config.intermediate_size) # 5120

    student_name = teacher_name+'_minus_'+str(layer_to_remove)
    student.save_pretrained(student_name, safe_serialization=False)
    config.save_pretrained(student_name, safe_serialization=False)
    tokeniser.save_pretrained(student_name, safe_serialization=False)

model_name = 'InstaDeepAI/nucleotide-transformer-500m-human-ref'
make_student(teacher_name=model_name, layer_to_remove=7)
# make_student(teacher_name=model_name, layer_to_remove=8)
# make_student(teacher_name=model_name, layer_to_remove=9)
# make_student(teacher_name=model_name, layer_to_remove=10)
# make_student(teacher_name=model_name, layer_to_remove=11)
# make_student(teacher_name=model_name, layer_to_remove=12)
# make_student(teacher_name=model_name, layer_to_remove=13)
# make_student(teacher_name=model_name, layer_to_remove=14)
# make_student(teacher_name=model_name, layer_to_remove=15)
# make_student(teacher_name=model_name, layer_to_remove=16)
# make_student(teacher_name=model_name, layer_to_remove=17)
# make_student(teacher_name=model_name, layer_to_remove=18)
# make_student(teacher_name=model_name, layer_to_remove=19)
# make_student(teacher_name=model_name, layer_to_remove=20)
# make_student(teacher_name=model_name, layer_to_remove=21)
# make_student(teacher_name=model_name, layer_to_remove=22)
# make_student(teacher_name=model_name, layer_to_remove=23)

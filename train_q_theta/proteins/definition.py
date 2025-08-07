"""
Methods for loading the base OPT-125 model.
"""

import torch
from transformers import AutoModelForSeq2SeqLM, AlbertTokenizer
from transformers import BitsAndBytesConfig
from peft import prepare_model_for_kbit_training

MODEL = "Rostlab/prot_t5_xl_uniref50"

def load_model(device_map='auto', quantize=True):
    """Loads bfloat16 falcon model for use with LoRAs."""

    if quantize:
        # quantization config 
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            load_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    else:
        quant_config = None

    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL,
        device_map = device_map,
        torch_dtype=torch.bfloat16,
        quantization_config = quant_config
    )
    if quant_config is not None:
        model = prepare_model_for_kbit_training(model)
        
    model.gradient_checkpointing_disable()
    return model
    
def load_tokenizer(model,cache_dir=None, trajectory=None):
    tokenizer = AlbertTokenizer.from_pretrained('Rostlab/prot_t5_xl_uniref50')
    toks_to_add = ["0", "1", "2","3","4","5","6","7","8","9","-"]
    tokenizer.add_tokens(toks_to_add)
    toks_to_add = ["[END]"]
    for i in range(0, 85):
        toks_to_add.append(f"[SEQ{i}]")
        toks_to_add.append(f"[/SEQ{i}]")
    tokenizer.add_tokens(toks_to_add, special_tokens=True)
    model.resize_token_embeddings(len(tokenizer))
    return tokenizer, model




import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from transformers import BitsAndBytesConfig
from peft import prepare_model_for_kbit_training

MODEL = "t5-base"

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
    tokenizer = AutoTokenizer.from_pretrained('t5-base')
    toks_to_add = []
    for i in range(0, 256):
        toks_to_add.append(f"[garbage{i}]")
    toks_to_add.append("[END]")
    for i in range(0, 85):
        toks_to_add.append(f"[SEQ{i}]")
        toks_to_add.append(f"[/SEQ{i}]")
    tokenizer.add_tokens(toks_to_add, special_tokens=True)
    model.resize_token_embeddings(len(tokenizer))
    return tokenizer, model

def load_tokenizer_quark(model,cache_dir=None, trajectory=None):
    tokenizer = AutoTokenizer.from_pretrained('t5-base')
    toks_to_add = []
    for i in range(0, 128):
        toks_to_add.append(f"[garbage{i}]")
    toks_to_add = ["[END]"]
    for i in range(0, 85):
        toks_to_add.append(f"[SEQ{i}]")
        toks_to_add.append(f"[/SEQ{i}]")
    for i in range(0, 5):
        toks_to_add.append(f"<reward{i}>")
    tokenizer.add_tokens(toks_to_add, special_tokens=True)
    model.resize_token_embeddings(len(tokenizer))
    return tokenizer, model


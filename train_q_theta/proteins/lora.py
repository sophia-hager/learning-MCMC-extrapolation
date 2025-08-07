"""Methods for training LoRAs with existing base model."""

from peft import LoraConfig, get_peft_model

def convert_to_lora_model(model, r=16, lora_alpha=32, lora_dropout=0.05):
    """Prepares model for lora training of attention layers only."""
    config = LoraConfig(
        r = r,
        lora_alpha = lora_alpha,
        target_modules = ["q","k","v","o","wi","wo"],
        lora_dropout= lora_dropout,
        bias = "none",
        task_type = "SEQ_2_SEQ_LM"
    )
    return get_peft_model(model, config)
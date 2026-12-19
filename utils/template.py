"""
To support TRL supervised fine-tuning. Right now, we need to manually set the template here.
"""

alpaca_template = """Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{} 

### Response: {}{}"""

vicuna_template = """A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions. USER: {} ASSISTANT: {}{}"""

TEMPLATE_DICT = {
    'alpaca': (alpaca_template, '\n### Response:'),
    'vicuna': (vicuna_template, ' ASSISTANT:'),
}


def get_response_template_ids(tokenizer, template_name):
    """Match the marker as it occurs in the formatted prompt.

    Llama 3 tokenizes the space and adjacent newlines as one token. In
    that case the leading newline of the standalone marker never occurs.
    """
    template, marker = TEMPLATE_DICT[template_name]
    prefix = tokenizer.encode(template.format("Example", "", "").rstrip(), add_special_tokens=False)
    for candidate in (marker, marker.lstrip("\n")):
        ids = tokenizer.encode(candidate, add_special_tokens=False)
        if ids and prefix[-len(ids):] == ids:
            return ids
    raise ValueError(f"Cannot locate the {template_name} response marker in the tokenized prompt")


def get_formatting_prompts_func(template_name, eos_token):
    overall_temp, response_temp = TEMPLATE_DICT[template_name]
    def formatting_prompts_func(example):    
        output_texts = []    
        for i in range(len(example['instruction'])):    
            text = overall_temp.format(example['instruction'][i], example['response'][i], eos_token)    
            output_texts.append(text)    
        return output_texts    
    
    return formatting_prompts_func, response_temp

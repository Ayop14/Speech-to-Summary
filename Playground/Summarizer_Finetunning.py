from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, TrainingArguments, Trainer, DataCollatorForSeq2Seq
from transformers import TrainingArguments, Trainer
import evaluate
from torch.cuda import empty_cache
import os

# 1 Load Dataset 
dataset = load_dataset("csebuetnlp/xlsum", "spanish")

# 2 Load Tokenizer and Model
model_name = "csebuetnlp/mT5_multilingual_XLSum"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# Turn model Lighter to train - Train only last block and last lm head
# model.gradient_checkpointing_enable()
model.config.use_cache = False # Must be disabled
# os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

# Freeze encoder
for param in model.encoder.parameters():
    param.requires_grad = False

# Freeze all decoder layers except the last one
for name, param in model.decoder.named_parameters():
    if "block.11" not in name:
        param.requires_grad = False
    else: 
        param.requires_grad = True

# Train last layer 
for param in model.lm_head.parameters():
    param.requires_grad = True


# Verify Setup
print("Parameters to train:")
for name, param in model.named_parameters():
    if param.requires_grad:
        print("  ", name)


# 3 Preprocess Dataset
max_input_length = 512
max_target_length = 84

def preprocess_function(batch):
    inputs = ["summarize: " + doc for doc in batch["text"]]
    model_inputs = tokenizer(
        inputs,
        max_length=max_input_length,
        truncation=True,
        padding="max_length"
    )
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(
            batch["summary"],
            max_length=max_target_length,
            truncation=True,
            padding="max_length"
        )
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

tokenized_datasets = dataset.map(preprocess_function, batched=True, remove_columns=dataset["train"].column_names)


# 4 Define data collator
data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

# 5 Define metric
rouge = evaluate.load("rouge")

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
    result = rouge.compute(predictions=decoded_preds, references=decoded_labels)
    return {k: round(v, 4) for k, v in result.items()}

# 6 Training arguments
training_args = TrainingArguments(
    output_dir="./finetuned-mt5-spanish",
    learning_rate=2e-5,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    num_train_epochs=2,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_dir='./logs',
    load_best_model_at_end=True,
    push_to_hub=False,
    # fp16=True, # Mixed Precision 
    # fp16_full_eval=False,
    # gradient_accumulation_steps=8,

)

# 7 Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"].select(range(200)),   # subset for quick test
    eval_dataset=tokenized_datasets["validation"].select(range(50)),
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

# 8. Train!
empty_cache()
trainer.train()
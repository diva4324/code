import os
import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration, Trainer, TrainingArguments
from datasets import load_dataset

# Disable Weights & Biases logging (optional)
os.environ["WANDB_DISABLED"] = "true"

# Load T5 model and tokenizer
model_name = "t5-base"
tokenizer = T5Tokenizer.from_pretrained(model_name)
model = T5ForConditionalGeneration.from_pretrained(model_name)

#  Load dataset (Gigaword)
dataset = load_dataset("gigaword", trust_remote_code=True)

# Select training and validation samples
train_data = dataset["train"].select(range(5000))  # Train on 5000 samples
val_data = dataset["validation"].select(range(1000))  # Validate on 1000 samples

# Preprocessing function
def preprocess_function(examples):
    inputs = ["generate title: " + text for text in examples["document"]]
    targets = examples["summary"]

    model_inputs = tokenizer(inputs, max_length=512, truncation=True, padding="max_length")
    labels = tokenizer(targets, max_length=20, truncation=True, padding="max_length")

    # Convert padding tokens to -100
    labels["input_ids"] = [
        [(l if l != tokenizer.pad_token_id else -100) for l in label] for label in labels["input_ids"]
    ]

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

# Tokenize dataset
train_tokenized = train_data.map(preprocess_function, batched=True)
val_tokenized = val_data.map(preprocess_function, batched=True)

#  Define training arguments
training_args = TrainingArguments(
    output_dir="./t5_finetuned",
    num_train_epochs=10,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    logging_dir="./logs",
    evaluation_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    load_best_model_at_end=True,  # Load best checkpoint at the end
    report_to="none",  # Disable logging services
)

# Define Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_tokenized,
    eval_dataset=val_tokenized,
)

# Train model
trainer.train()

# Save fine-tuned model
model.save_pretrained("t5_finetuned")
tokenizer.save_pretrained("t5_finetuned")

#  Load fine-tuned model for inference
tokenizer = T5Tokenizer.from_pretrained("t5_finetuned")
model = T5ForConditionalGeneration.from_pretrained("t5_finetuned")

#  Title generation function
def generate_title(news_paragraph):
    input_text = "generate title: " + news_paragraph
    inputs = tokenizer(input_text, return_tensors="pt", max_length=512, truncation=True)

    summary_ids = model.generate(
        inputs["input_ids"],
        max_length=30,
        num_beams=5,
        early_stopping=True,
        length_penalty=1.2
    )

    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)

#  Test the model
if __name__ == "__main__":
    test_text = "The stock market saw a significant increase today, with major indices closing at record highs."
    generated_title = generate_title(test_text)
    print("Generated Title:", generated_title)

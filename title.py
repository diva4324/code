
from datasets import load_dataset

dataset = load_dataset("gigaword", trust_remote_code=True)

from transformers import T5Tokenizer, T5ForConditionalGeneration
from datasets import load_dataset
import torch
import os

# Disable Weights & Biases logging
os.environ["WANDB_DISABLED"] = "true"

# Load T5 model and tokenizer
model_name = "t5-base"
tokenizer = T5Tokenizer.from_pretrained(model_name)
model = T5ForConditionalGeneration.from_pretrained(model_name)

# Load dataset (Gigaword is better suited for title generation)
dataset = load_dataset("gigaword")

# Select training and validation samples
train_data = dataset["train"].select(range(5000))  # Train on 5000 samples
val_data = dataset["validation"].select(range(1000))  # Use 1000 samples for validation

# Preprocessing function
def preprocess_function(examples):
    inputs = ["generate title: " + text for text in examples["document"]]  # Use "document" column
    targets = examples["summary"]  # Use "summary" column (titles)

    model_inputs = tokenizer(inputs, max_length=512, truncation=True, padding="max_length")
    labels = tokenizer(targets, max_length=20, truncation=True, padding="max_length")

    # Convert padding tokens to -100 (ignored in loss computation)
    labels["input_ids"] = [
        [(l if l != tokenizer.pad_token_id else -100) for l in label] for label in labels["input_ids"]
    ]

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

# Tokenize train and validation sets
train_tokenized = train_data.map(preprocess_function, batched=True)
val_tokenized = val_data.map(preprocess_function, batched=True)

# Training setup
from transformers import Trainer, TrainingArguments

training_args = TrainingArguments(
    output_dir="./t5_finetuned",
    num_train_epochs=10,  # Increase epochs for better results
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    logging_dir='./logs',
    evaluation_strategy="epoch",  # Evaluate after each epoch
    save_strategy="epoch",  # Save model after each epoch
    save_total_limit=2,  # Keep last 2 checkpoints to save disk space
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_tokenized,
    eval_dataset=val_tokenized,  # Use validation set
)

# Train the model
trainer.train()

# Save fine-tuned model
model.save_pretrained("t5_finetuned")
tokenizer.save_pretrained("t5_finetuned")

# Load fine-tuned model for inference
tokenizer = T5Tokenizer.from_pretrained("t5_finetuned")
model = T5ForConditionalGeneration.from_pretrained("t5_finetuned")

# Title generation function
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

from transformers import Trainer, TrainingArguments

training_args = TrainingArguments(
    output_dir="./t5_finetuned",
    num_train_epochs=10,  # or the number of epochs left
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    logging_dir='./logs',
    evaluation_strategy="epoch",  # Evaluate after each epoch
    save_strategy="epoch",  # Save model after each epoch
    save_total_limit=2,  # Keep last 2 checkpoints to save disk space
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_tokenized,
    eval_dataset=val_tokenized,  # Use validation set
)

# Reloading the trainer state (if it exists)
trainer.train(resume_from_checkpoint=True)

model.save_pretrained("./t5_finetuned")
tokenizer.save_pretrained("./t5_finetuned")

model = T5ForConditionalGeneration.from_pretrained("./t5_finetuned")
tokenizer = T5Tokenizer.from_pretrained("./t5_finetuned")

news_paragraph = "Deputy Prime Minister Bishnu Prasad Paudel and Pokhara Metropolitan City Mayor Dhanraj Acharya, among others, were injured in the ballon explosion on Saturday.The government has formed an eight-member committee to investigate the balloon explosion that occurred during the inauguration of the Pokhara Visit Year 2025 event. A cabinet meeting held in Kathmandu on Sunday decided to form the committee under the leadership of Kaski Chief District Officer Bharat Mani Pandey.The committee comprises key officials, including the Chief Administrative Officer of Pokhara Metropolitan City, Shivraj Chaulagain, Kaski District Police Chief, Superintendent of Police Shyam Babu Oliya, Chief of the 24th Armed Police Battalion Headquarters in Hetaunda, Superintendent Surya Prasad Timilsina , and the Deputy Director of the National Investigation Department, Suresh Kumar Tiwari. The Assistant Chief District Officer of Kaski, Ganga Bahadur Chhetri has been designated the role of the secretary of the committee.“The committee, tasked with investigating the cause of the balloon explosion, has to submit a detailed report within 15 days,” an official at the Ministry of Home Affairs said.Deputy Prime Minister and Finance Minister Bishnu Prasad Paudel and Pokhara Metropolitan City Mayor Dhanraj Acharya, among others, were injured in the ballon explosion at the inauguration ceremony of Visit Pokhara Year, 2025 on Saturday. Both leaders are receiving treatment in Kirtipur Burn Hospital, Kathmandu."

title = generate_title(news_paragraph)
print("Generated Title:", title)



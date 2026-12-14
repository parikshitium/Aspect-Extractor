from transformers import DistilBertForSequenceClassification, TrainingArguments, Trainer
from preprocess import tokenizer,train_tokens, val_tokens
from transformers.utils import logging
logging.set_verbosity_error()

checkpoint = 'distilbert-base-uncased'

model = DistilBertForSequenceClassification.from_pretrained(
    checkpoint,
    num_labels=36,
    problem_type='multi_label_classification'
)
training_args = TrainingArguments(
    output_dir='/results',
    num_train_epochs=5,
    per_device_train_batch_size=8,
    load_best_model_at_end=True,
    eval_strategy='epoch',
    save_strategy='epoch'
)
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_tokens,
    eval_dataset=val_tokens,
    processing_class=tokenizer
)
trainer.train()
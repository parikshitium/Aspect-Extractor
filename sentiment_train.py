from transformers import DistilBertForSequenceClassification, Trainer, TrainingArguments
from sentiment_data import id2sentiment, sentiment2id
import torch
import torch.nn as nn
from sentiment_preprocess import train_tokens, val_tokens, tokenizer


model = DistilBertForSequenceClassification.from_pretrained(
    'distilbert-base-uncased',
    num_labels=3,
    id2label=id2sentiment,
    label2id=sentiment2id,
    problem_type='single_label_classification'
)


class WeightTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False,**kwargs):
        labels = inputs.pop('labels')
        outputs = model(**inputs)
        logits = outputs.get('logits')

        weights = torch.tensor([1.07,9.14,0.51], dtype=torch.float32,device=model.device) 
        loss_fct = nn.CrossEntropyLoss(weight=weights)
        loss = loss_fct(logits.view(-1,model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss

train_args = TrainingArguments(
    output_dir='./sentiment_results',
    num_train_epochs=3,
    per_device_train_batch_size=8,
    eval_strategy='epoch',
    save_strategy='epoch',
    load_best_model_at_end=True,
    metric_for_best_model='eval_loss',
    greater_is_better=False
)
trainer = WeightTrainer(
    model=model,
    args=train_args,
    train_dataset=train_tokens,
    eval_dataset=val_tokens,
    processing_class=tokenizer
)
trainer.train()
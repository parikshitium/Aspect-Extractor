from transformers import DistilBertForSequenceClassification, Trainer, TrainingArguments
from preprocess import test_tokens
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
from data import id2aspect


model = DistilBertForSequenceClassification.from_pretrained('./results/checkpoint-1984')


def compute_metrics(eval_preds):
    logits, labels = eval_preds
    probs = 1/(1+np.exp(-logits))
    preds = (probs > 0.5).astype(int)

    target_names = [
        id2aspect[i] for i in range(model.config.num_labels)
    ]
    report = classification_report(
        labels,
        preds,
        target_names=target_names,
        output_dict=True,
        zero_division=0
    )
    metrics = {
        'subset accuracy': accuracy_score(labels,preds),
        'macro_precision': report['macro avg']['precision'],
        'macro_recall': report['macro avg']['recall'],
        'macro_f1': report['macro avg']['f1-score'],
        'micro_precision': report['micro avg']['precision'],
        'micro_recall': report['micro avg']['recall'],
        'micro_f1': report['micro avg']['f1-score']
    }
    for label_name in target_names:
        metrics[f'{label_name}_precision'] = report[label_name]['precision']
        metrics[f'{label_name}_recall'] = report[label_name]['recall']
        metrics[f'{label_name}_f1'] = report[label_name]['f1-score']
    return metrics


eval_args = TrainingArguments(
    output_dir='./results',
    per_device_eval_batch_size=8,
    fp16=True
)
trainer = Trainer(
    model=model,
    args=eval_args,
    eval_dataset=test_tokens,
    compute_metrics=compute_metrics
)

results = trainer.evaluate()
print(results)

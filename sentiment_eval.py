from transformers import DistilBertForSequenceClassification, Trainer, TrainingArguments
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import numpy as np
from sentiment_data import id2sentiment
from sentiment_preprocess import test_tokens, test_data
from collections import defaultdict



model = DistilBertForSequenceClassification.from_pretrained('./sentiment_results/checkpoint-3464')

def compute_metrics(eval_preds):
    logits, labels = eval_preds
    preds = np.argmax(logits,axis=1)
    target_names = [
        id2sentiment[i] for i in range(model.config.num_labels)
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
        'micro_precision': accuracy_score(labels,preds),
        'micro_recall': accuracy_score(labels,preds),
        'micro_f1': accuracy_score(labels,preds)
    }
    for label_name in target_names:
        metrics[f'{label_name}_precision'] = report[label_name]['precision']
        metrics[f'{label_name}_recall'] = report[label_name]['recall']
        metrics[f'{label_name}_f1'] = report[label_name]['f1-score']
    return metrics

eval_args = TrainingArguments(
    output_dir='./sentiment_results',
    per_device_eval_batch_size=8,
    report_to='none',
    fp16=True
)
trainer = Trainer(
    model=model,
    args=eval_args,
    eval_dataset=test_tokens,
    compute_metrics=compute_metrics   
)
results = trainer.predict(test_tokens)
y_true = results.label_ids
y_pred = np.argmax(results.predictions, axis=-1)
cm = confusion_matrix(y_true, y_pred)
misclass = np.where(y_true != y_pred)[0]

'''for index in misclass[:5]:
    print(test_data[index]['text'])
    print(test_data[index]['aspect'])
    print(id2sentiment[y_true[index]])
    print(id2sentiment[y_pred[index]])
    print('--x--'*16)'''


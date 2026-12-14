from transformers import AutoTokenizer
from data import train_data, val_data, test_data


checkpoint = 'distilbert-base-uncased'

tokenizer = AutoTokenizer.from_pretrained(checkpoint)

def tokenize(data):
    return tokenizer(
        data['text'],
        truncation=True,
        padding='max_length',
        max_length=256
    )
train_tokens = train_data.map(
    tokenize,
    batched=True
)
val_tokens = val_data.map(
    tokenize,
    batched=True
)
test_tokens = test_data.map(
    tokenize,
    batched=True
)

train_tokens = train_tokens.select_columns(['input_ids','attention_mask','encoded_labels']).rename_column('encoded_labels','labels')
val_tokens = val_tokens.select_columns(['input_ids','attention_mask','encoded_labels']).rename_column('encoded_labels','labels')
test_tokens = test_tokens.select_columns(['input_ids','attention_mask','encoded_labels']).rename_column('encoded_labels','labels')

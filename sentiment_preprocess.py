from transformers import AutoTokenizer
from sentiment_data import train_data,val_data,test_data
import torch

tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')

def tokenize(data):
    return tokenizer(
        data['text'],
        data['aspect'],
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

train_tokens = train_tokens.select_columns(['input_ids','attention_mask','sentiment_id']).rename_column('sentiment_id','labels').with_format('torch')
val_tokens = val_tokens.select_columns(['input_ids','attention_mask','sentiment_id']).rename_column('sentiment_id','labels').with_format('torch')
test_tokens = test_tokens.select_columns(['input_ids','attention_mask','sentiment_id']).rename_column('sentiment_id','labels').with_format('torch')

print(train_tokens[0])
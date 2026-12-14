from datasets import load_dataset, Sequence, Value
from collections import Counter



dataset = load_dataset('jordiclive/FABSA')

aspects = Counter(
    sentiment for review in dataset['train']['labels']
    for aspect, sentiment in review
)

train_data = dataset['train']
val_data = dataset['validation']
test_data = dataset['test']


sentiment2id = {
    'negative': 0,
    'neutral': 1,
    'positive': 2
}
id2sentiment = {v: k for k, v in sentiment2id.items()}
aspect2id = {
    'Online experience: App website': 0,
    'Company brand: General satisfaction': 1,
    'Purchase booking experience: Ease of use': 2,
    'Staff support: Attitude of staff': 3,
    'Value: Price value for money': 4,
    'Logistics rides: Speed': 5,
    'Company brand: Competitor': 6,
    'Account management: Account access': 7,
    'Value: Discounts promotions': 8,
    'Staff support: Phone': 9,
    'Company brand: Reviews': 10,
    'Staff support: Email': 11
}
id2aspect = {v: k for k,v in aspect2id.items()}
label2id = {}
id2label = {}
idx = 0
for aspect_id in range(12):
    for sentiment_id in range(3):
        label2id[(aspect_id,sentiment_id)] = idx
        id2label[idx] = (aspect_id,sentiment_id)
        idx += 1

def encode_labels(labels):
    ls = [0.0 for i in range(36)]
    for aspect, sentiment in labels:
        aspect_id = aspect2id[aspect]
        sentiment_id = sentiment2id[sentiment]
        id = label2id[(aspect_id,sentiment_id)]
        ls[id] = 1.0
    return ls

def map_fn(example):
    example['encoded_labels'] = encode_labels(example['labels'])
    return example

train_data = train_data.map(map_fn)
val_data = val_data.map(map_fn)
test_data = test_data.map(map_fn)

train_data = train_data.cast_column('encoded_labels', Sequence(Value('float32')))
val_data = val_data.cast_column('encoded_labels', Sequence(Value('float32')))
test_data = test_data.cast_column('encoded_labels', Sequence(Value('float32')))
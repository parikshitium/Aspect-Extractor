from datasets import load_dataset, Dataset
from collections import defaultdict, Counter

dataset = load_dataset('jordiclive/FABSA')


def transform(data):
    records = []
    for row in data:
        aspect_sentis = defaultdict(set)
        for aspect, sentiment in row['labels']:
            aspect_sentis[aspect.strip()].add(sentiment.strip().lower())
        for aspect, sents in aspect_sentis.items():
            if len(sents) == 1:
                records.append({
                    'text': row['text'],
                    'aspect': aspect,
                    'sentiment': next(iter(sents))
                })
    return Dataset.from_list(records)

train_data = transform(dataset['train'])
val_data = transform(dataset['validation'])
test_data = transform(dataset['test'])

aspect2id = set()
for row in train_data:
    aspect2id.add(row['aspect'])
aspect2id = {aspect: idx for idx, aspect in enumerate(sorted(aspect2id))}
id2aspect = {aspect: idx for idx, aspect in aspect2id.items()}

sentiment2id = set()
for row in train_data:
    sentiment2id.add(row['sentiment'])
sentiment2id = {sentiment: idx for idx, sentiment in enumerate(sorted(sentiment2id))}
id2sentiment = {sentiment: idx for idx, sentiment in sentiment2id.items()}

def map_fn(row):
    aspect_id = aspect2id[row['aspect']]
    sentiment_id = sentiment2id[row['sentiment']]
    return {
        'aspect_id': aspect_id,
        'sentiment_id': sentiment_id
    }

train_data = train_data.map(map_fn)
val_data = val_data.map(map_fn)
test_data = test_data.map(map_fn)

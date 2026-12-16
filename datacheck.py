from datasets import load_dataset
from collections import defaultdict, Counter


data = load_dataset('jordiclive/FABSA')

counts = Counter()

for row in data['test']:
    aspects = defaultdict(set)
    for aspect, sentiment in row['labels']:
        aspects[aspect.strip()].add(sentiment.strip().lower())
    for sents in aspects.values():
        if len(sents) == 1:
            counts[next(iter(sents))] += 1

print('test')
print('Total usable examples:', sum(counts.values()))
print('Negative examples:', counts['negative'])
print('Neutral examples:', counts['neutral'])
print('Positive examples:', counts['positive'])
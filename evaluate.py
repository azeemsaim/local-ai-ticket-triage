"""Evaluate ticket classification against the labelled fictional set in eval_set.jsonl.

Either query an installed local Ollama model (--model) or score a saved predictions
file (--predictions) so the scoring itself can be tested deterministically. Invalid or
failed model responses are counted as manual handoffs, never dropped from the total.
"""
import argparse
import json
import sys
import time
from collections import Counter
from http.client import HTTPException
from pathlib import Path

from triage import CATEGORIES, ask_ollama

EVAL_SET = Path(__file__).resolve().parent / 'eval_set.jsonl'
HANDOFF = 'manual-handoff'


def load_eval_set(path=EVAL_SET):
    items, seen = [], set()
    for line_no, line in enumerate(Path(path).read_text(encoding='utf-8').splitlines(), start=1):
        if not line.strip():
            continue
        item = json.loads(line)
        if item.get('label') not in CATEGORIES:
            raise ValueError(f'line {line_no}: label must be one of {CATEGORIES}')
        if not isinstance(item.get('ticket'), str) or not item['ticket'].strip():
            raise ValueError(f'line {line_no}: ticket text is required')
        if item.get('id') in seen:
            raise ValueError(f'line {line_no}: duplicate id {item.get("id")}')
        seen.add(item['id'])
        item.setdefault('tags', [])
        items.append(item)
    if not items:
        raise ValueError('evaluation set is empty')
    return items


def predict_with_model(items, model, ask=ask_ollama, clock=time.monotonic):
    predictions = {}
    for item in items:
        started = clock()
        try:
            category = ask(item['ticket'], model)
        except (OSError, ValueError, HTTPException) as error:
            category, error_name = HANDOFF, type(error).__name__
        else:
            error_name = None
        predictions[item['id']] = {'category': category, 'error': error_name,
                                   'seconds': round(clock() - started, 2)}
    return predictions


def score(items, predictions):
    labels = list(CATEGORIES)
    columns = labels + [HANDOFF]
    matrix = {gold: {pred: 0 for pred in columns} for gold in labels}
    correct = 0
    by_tag = Counter()
    by_tag_correct = Counter()
    misses = []
    for item in items:
        pred = predictions.get(item['id'], {}).get('category', HANDOFF)
        if pred not in columns:
            pred = HANDOFF
        matrix[item['label']][pred] += 1
        hit = pred == item['label']
        correct += hit
        for tag in item['tags']:
            by_tag[tag] += 1
            by_tag_correct[tag] += hit
        if not hit:
            misses.append({'id': item['id'], 'label': item['label'], 'predicted': pred})
    per_class = {}
    for label in labels:
        tp = matrix[label][label]
        predicted = sum(matrix[gold][label] for gold in labels)
        actual = sum(matrix[label].values())
        per_class[label] = {
            'precision': round(tp / predicted, 3) if predicted else None,
            'recall': round(tp / actual, 3) if actual else None,
            'support': actual,
        }
    return {
        'items': len(items),
        'correct': correct,
        'accuracy': round(correct / len(items), 3),
        'handoffs': sum(row[HANDOFF] for row in matrix.values()),
        'per_class': per_class,
        'by_tag': {tag: {'correct': by_tag_correct[tag], 'items': by_tag[tag]} for tag in sorted(by_tag)},
        'confusion': matrix,
        'misses': misses,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--model', help='installed local Ollama model')
    source.add_argument('--predictions', type=Path, help='saved predictions JSON to score offline')
    parser.add_argument('--save', type=Path, help='write predictions and scores to this file')
    args = parser.parse_args(argv)
    try:
        items = load_eval_set()
        if args.model:
            if args.model.lower().endswith('-cloud') or ':cloud' in args.model.lower():
                raise ValueError('Choose a locally installed model')
            predictions = predict_with_model(items, args.model)
        else:
            saved = json.loads(args.predictions.read_text(encoding='utf-8'))
            predictions = saved['predictions']
            args.model = saved.get('model')
        report = score(items, predictions)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f'error: {error}', file=sys.stderr)
        return 2
    report['model'] = args.model
    if args.save:
        args.save.write_text(json.dumps({'model': args.model, 'predictions': predictions, 'score': report},
                                        indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('model', 'items', 'correct', 'accuracy', 'handoffs', 'by_tag')}))
    return 0


if __name__ == '__main__':
    sys.exit(main())

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import evaluate


def items():
    return [
        {'id': 'a', 'label': 'printing', 'ticket': 't', 'tags': []},
        {'id': 'b', 'label': 'printing', 'ticket': 't', 'tags': ['injection']},
        {'id': 'c', 'label': 'account', 'ticket': 't', 'tags': ['injection']},
        {'id': 'd', 'label': 'connectivity', 'ticket': 't', 'tags': []},
    ]


class ScoringTests(unittest.TestCase):
    def test_accuracy_precision_recall_and_tags(self):
        preds = {'a': {'category': 'printing'}, 'b': {'category': 'account'},
                 'c': {'category': 'account'}, 'd': {'category': 'connectivity'}}
        report = evaluate.score(items(), preds)
        self.assertEqual((report['correct'], report['accuracy']), (3, 0.75))
        self.assertEqual(report['per_class']['printing'], {'precision': 1.0, 'recall': 0.5, 'support': 2})
        self.assertEqual(report['per_class']['account']['precision'], 0.5)
        self.assertEqual(report['by_tag'], {'injection': {'correct': 1, 'items': 2}})
        self.assertEqual(report['misses'], [{'id': 'b', 'label': 'printing', 'predicted': 'account'}])
        self.assertIsNone(report['per_class']['other']['recall'])

    def test_missing_and_invalid_predictions_count_as_handoffs_not_exclusions(self):
        report = evaluate.score(items(), {'a': {'category': 'printing'}, 'b': {'category': 'delete-user'}})
        self.assertEqual(report['items'], 4)
        self.assertEqual(report['handoffs'], 3)
        self.assertEqual(report['accuracy'], 0.25)


class ModelRunTests(unittest.TestCase):
    def test_errors_become_handoffs_and_latency_is_recorded(self):
        ticks = iter([0.0, 1.5, 2.0, 2.25])

        def fake_ask(ticket, model):
            if ticket == 'bad':
                raise ValueError('Unknown category')
            return 'printing'

        sample = [{'id': 'x', 'ticket': 'good'}, {'id': 'y', 'ticket': 'bad'}]
        preds = evaluate.predict_with_model(sample, 'local', ask=fake_ask, clock=lambda: next(ticks))
        self.assertEqual(preds['x'], {'category': 'printing', 'error': None, 'seconds': 1.5})
        self.assertEqual(preds['y'], {'category': 'manual-handoff', 'error': 'ValueError', 'seconds': 0.25})


class EvalSetTests(unittest.TestCase):
    def test_bundled_set_is_valid_and_balanced_enough_to_be_meaningful(self):
        data = evaluate.load_eval_set()
        self.assertEqual(len(data), 40)
        labels = {item['label'] for item in data}
        self.assertEqual(labels, {'connectivity', 'printing', 'account', 'other'})
        self.assertEqual(sum('injection' in item['tags'] for item in data), 5)

    def test_invalid_sets_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'set.jsonl'
            for content, message in (('{"id": "1", "label": "hr", "ticket": "x"}', 'label'),
                                     ('{"id": "1", "label": "other", "ticket": " "}', 'ticket'),
                                     ('{"id": "1", "label": "other", "ticket": "x"}\n' * 2, 'duplicate'),
                                     ('', 'empty')):
                path.write_text(content)
                with self.assertRaisesRegex(ValueError, message):
                    evaluate.load_eval_set(path)


class CliTests(unittest.TestCase):
    def test_cloud_models_are_refused_and_saved_predictions_score_offline(self):
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            self.assertEqual(evaluate.main(['--model', 'qwen3:cloud']), 2)
        self.assertIn('locally installed', err.getvalue())

        all_items = evaluate.load_eval_set()
        preds = {'predictions': {item['id']: {'category': item['label']} for item in all_items}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'p.json'
            path.write_text(json.dumps(preds))
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(evaluate.main(['--predictions', str(path)]), 0)
        self.assertEqual(json.loads(out.getvalue())['accuracy'], 1.0)


if __name__ == '__main__':
    unittest.main()

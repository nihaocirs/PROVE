"""Compute human agreement, wrong acceptance and success rejection by episode ID."""
import argparse
import json
from pathlib import Path


def index_rows(rows):
    index = {}
    for row in rows:
        if row['episode_id'] in index or row['label'] not in ('SUCCESS', 'FAILURE'):
            raise ValueError('Rows require unique episode IDs and binary labels')
        index[row['episode_id']] = row
    if not index:
        raise ValueError('Evaluation set is empty')
    return index


def score(predictions, references):
    pred = index_rows(predictions)
    ref = index_rows(references)
    if pred.keys() != ref.keys():
        raise ValueError('Predictions and human labels must cover exactly the same episodes')
    counts = {'true_success': 0, 'true_failure': 0, 'wrong_acceptance': 0, 'success_rejection': 0}
    for eid, truth in ref.items():
        actual, answer = truth['label'], pred[eid]['label']
        if actual == 'SUCCESS':
            counts['true_success' if answer == 'SUCCESS' else 'success_rejection'] += 1
        else:
            counts['true_failure' if answer == 'FAILURE' else 'wrong_acceptance'] += 1
    human_successes = counts['true_success'] + counts['success_rejection']
    human_failures = counts['true_failure'] + counts['wrong_acceptance']
    return {'episodes': len(ref), 'human_successes': human_successes, 'human_failures': human_failures,
            'agreement_percent': 100 * (counts['true_success'] + counts['true_failure']) / len(ref),
            'wrong_acceptance_percent': 100 * counts['wrong_acceptance'] / human_failures if human_failures else None,
            'success_rejection_percent': 100 * counts['success_rejection'] / human_successes if human_successes else None,
            'counts': counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, required=True, help='Directory written by evaluate.py')
    parser.add_argument('--labels', type=Path, required=True, help='List of episode_id and human label objects')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--methods', nargs='+', choices=['M1', 'M2', 'M3'], default=['M1', 'M2', 'M3'])
    args = parser.parse_args()
    labels = json.loads(args.labels.read_text())
    report = {method: score(json.loads((args.predictions / (method + '.json')).read_text()), labels)
              for method in args.methods}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

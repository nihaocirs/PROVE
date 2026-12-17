"""Reference-free single-forward inference and diagnosis-guided rewards."""
import argparse
import json
from pathlib import Path

from data import file_hash, load_rows, load_schema
from model import Lite
from reward import terminal_reward


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--schema', type=Path, default=Path(__file__).parent / 'schema.json')
    parser.add_argument('--balanced', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh prediction output')
    metadata = json.loads((args.checkpoint / 'metadata.json').read_text())
    schema = load_schema(args.schema)
    if metadata['schema'] != schema:
        raise ValueError('Checkpoint schema differs from the selected registry')
    rows = load_rows(args.manifest, schema)
    model = Lite(args.base, schema, metadata['config'], checkpoint=args.checkpoint, balanced=args.balanced).eval()
    predictions = []
    for row in rows:
        result = model.predict(row)
        result.update(terminal_reward(row['task'], result['checks'], result['label'], schema))
        predictions.append(result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(predictions, ensure_ascii=False, indent=2))
    print(json.dumps({'episodes': len(predictions), 'checkpoint': str(args.checkpoint),
                      'manifest_sha256': file_hash(args.manifest),
                      'functionality_checkpoint': metadata['training']['functionality_only']}))


if __name__ == '__main__':
    main()

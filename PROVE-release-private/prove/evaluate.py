"""Evaluate M1, M2 and M3 with one frozen Qwen3-VL model."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path

from prompts import VIEWS, specification, verification

METHOD_STAGE = {'M1': 1, 'M2': 2, 'M3': 3}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def atomic_write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def parse_json(raw):
    for i, char in enumerate(raw):
        if char == '{':
            try:
                result = json.JSONDecoder().raw_decode(raw[i:])[0]
                if isinstance(result, dict):
                    return result
            except ValueError:
                pass
    raise ValueError('Model output is not a JSON object')


def validate_conditions(value):
    conditions = value.get('conditions')
    if not isinstance(conditions, list) or not conditions:
        raise ValueError('Conditions must be a nonempty list')
    if any(not isinstance(c, dict) or not isinstance(c.get('requirement'), str) or
           not c['requirement'].strip() for c in conditions):
        raise ValueError('Each condition requires nonempty physical-postcondition text')
    return conditions


def prepare_row(source, manifest_dir, max_stage):
    row = dict(source)
    if not isinstance(row.get('episode_id'), str) or not row['episode_id']:
        raise ValueError('episode_id must be a nonempty string')
    if not isinstance(row.get('instruction'), str) or not row['instruction'].strip():
        raise ValueError('instruction must be nonempty text')
    if len(row.get('frames', [])) != 6:
        raise ValueError('Exactly six terminal timestamps are required')
    times = [f['relative_seconds'] for f in row['frames']]
    if any(not isinstance(t, (int, float)) or not math.isfinite(t) for t in times):
        raise ValueError('Frame timestamps must be finite numbers')
    if not all(a < b for a, b in zip(times, times[1:])) or times[0] < -1.001 or abs(times[-1]) > .001:
        raise ValueError('Six distinct ordered terminal-second timestamps must end at zero')
    paths = []

    def image_path(value):
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = manifest_dir / path
        path = path.resolve(strict=True)
        if not path.is_file():
            raise ValueError(f'Image is not a file: {path}')
        paths.append(path)
        return str(path)

    row['frames'] = []
    for frame in source['frames']:
        if set(frame['views']) != set(VIEWS):
            raise ValueError('Each timestamp requires left, right and wrist views')
        row['frames'].append({'relative_seconds': frame['relative_seconds'],
                              'views': {v: image_path(frame['views'][v]) for v in VIEWS}})
    if max_stage >= 2:
        row['initial_image'] = image_path(row['initial_image'])
        row['object_reference'] = image_path(row['object_reference'])
    if max_stage >= 3:
        row['goal_image'] = image_path(row['goal_image'])
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    return row, hashes


def run_case(row, methods, judge, cache_path, image_hashes):
    state = json.loads(cache_path.read_text()) if cache_path.exists() else {
        'episode_id': row['episode_id'], 'image_sha256': image_hashes, 'conditions': {}, 'results': {}}
    if state['episode_id'] != row['episode_id'] or state['image_sha256'] != image_hashes:
        raise ValueError('Cached case no longer matches the input images')
    # Generate and persist the complete specification prefix before any outcome verification.
    for stage in range(1, max(METHOD_STAGE[m] for m in methods) + 1):
        key = str(stage)
        if key not in state['conditions']:
            previous = state['conditions'].get(str(stage - 1))
            state['conditions'][key] = validate_conditions(judge(specification(row, stage, previous)))
            atomic_write(cache_path, state)
        else:
            validate_conditions({'conditions': state['conditions'][key]})
    for method in methods:
        if method in state['results']:
            continue
        conditions = state['conditions'][str(METHOD_STAGE[method])]
        locked = digest(conditions)
        verdict = judge(verification(row, conditions))
        if verdict.get('label') not in ('SUCCESS', 'FAILURE') or not isinstance(verdict.get('reason'), str) or not verdict['reason'].strip():
            raise ValueError('Verification requires a binary label and a nonempty reason')
        if digest(conditions) != locked:
            raise ValueError('Fixed conditions were modified during verification')
        state['results'][method] = {'episode_id': row['episode_id'], 'task': row.get('task'), 'instruction': row['instruction'], 'method': method,
                                    'conditions': conditions, 'conditions_sha256': locked,
                                    'label': verdict['label'], 'reason': verdict['reason']}
        atomic_write(cache_path, state)
    return state['results']


class Judge:
    def __init__(self, model_path, config):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.torch = torch
        self.config = config
        torch.manual_seed(config['seed'])
        limits = {i: max(0, torch.cuda.mem_get_info(i)[0] - 2 * 1024**3)
                  for i in range(torch.cuda.device_count())}
        placement = {'device_map': 'balanced', 'max_memory': {**limits, 'cpu': '0GiB'}} if limits else {}
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            str(model_path), dtype=torch.bfloat16, **placement).eval()
        self.model.requires_grad_(False)
        self.processor = AutoProcessor.from_pretrained(
            str(model_path), min_pixels=config['min_pixels'], max_pixels=config['max_pixels'])

    def __call__(self, messages):
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors='pt').to(self.model.device)
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=self.config['max_new_tokens'], do_sample=False)
        raw = self.processor.batch_decode(output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
        return parse_json(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--methods', nargs='+', choices=list(METHOD_STAGE), default=list(METHOD_STAGE))
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    config = json.loads((root / 'config.json').read_text())
    rows = json.loads(args.manifest.read_text())
    if not isinstance(rows, list) or not rows or any(not isinstance(r, dict) for r in rows):
        parser.error('Manifest must be a nonempty list of episode objects')
    ids = [r.get('episode_id') for r in rows]
    if any(not isinstance(e, str) or not e for e in ids) or len(set(ids)) != len(ids):
        parser.error('Episode IDs must be nonempty and unique')
    methods = list(dict.fromkeys(args.methods))
    identity = {'manifest_sha256': hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                'model': str(args.model.resolve()), 'methods': methods, 'config': config,
                'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in (root / 'evaluate.py', root / 'prompts.py')}}
    args.output.mkdir(parents=True, exist_ok=True)
    lock_handle = (args.output / '.writer.lock').open('a')
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error('Another evaluator is writing to this output directory')
    run_path = args.output / 'run.json'
    if run_path.exists() and json.loads(run_path.read_text()) != identity:
        parser.error('Output directory belongs to a different model, manifest, configuration or source revision')
    atomic_write(run_path, identity)
    judge = Judge(args.model, config)
    predictions = {m: [] for m in methods}
    failed = []
    for source in rows:
        try:
            row, hashes = prepare_row(source, args.manifest.resolve().parent, max(METHOD_STAGE[m] for m in methods))
            cache = args.output / 'cases' / (hashlib.sha256(row['episode_id'].encode()).hexdigest() + '.json')
            results = run_case(row, methods, judge, cache, hashes)
            for method in methods:
                predictions[method].append(results[method])
        except Exception as error:
            failed.append({'episode_id': source['episode_id'], 'error_type': type(error).__name__, 'error': str(error)})
        print(json.dumps({'processed': sum(len(v) for v in predictions.values()) // len(methods),
                          'technical_errors': len(failed), 'total': len(rows)}), flush=True)
    for method in methods:
        atomic_write(args.output / (method + '.json'), predictions[method])
    atomic_write(args.output / 'errors.json', failed)
    if failed:
        raise SystemExit('Incomplete evaluation; see errors.json. Rerun the same command to reuse completed cases.')


if __name__ == '__main__':
    main()

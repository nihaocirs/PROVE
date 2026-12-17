"""Reference-free PROVE-Lite inputs and fixed condition schema loader."""
import hashlib
import json
import math
from pathlib import Path

VIEWS = ('left', 'right', 'wrist')
STATUSES = ('SATISFIED', 'UNMET')


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_schema(path):
    schema = json.loads(Path(path).read_text())
    if len(schema['action_specs']) != 65 or len(schema['observations']) != 44:
        raise ValueError('Expected a 65-action, 44-class schema')
    if not .5 < schema['binary_weight'] <= 1:
        raise ValueError('Binary reward weight must exceed one half')
    if any(not math.isfinite(v['penalty']) or not 0 <= v['penalty'] <= 1 for v in schema['observations'].values()):
        raise ValueError('Class penalties must lie in the unit interval')
    for task, spec in schema['action_specs'].items():
        if not spec['conditions'] or abs(sum(c['weight'] for c in spec['conditions'].values()) - 1) > 1e-9:
            raise ValueError(f'Invalid condition weights for {task}')
        for condition, item in spec['conditions'].items():
            if not item['allowed'] or any(k not in schema['observations'] or k.split('.')[0] != condition for k in item['allowed']):
                raise ValueError(f'Invalid allowed classes for {task}/{condition}')
    return schema


def validate_frames(row):
    frames = row['frames']
    if len(frames) != 6:
        raise ValueError('Six terminal timestamps required')
    times = [f['relative_seconds'] for f in frames]
    if any(not isinstance(t, (int, float)) or not math.isfinite(t) for t in times):
        raise ValueError('Timestamps must be finite numbers')
    if not all(a < b for a, b in zip(times, times[1:])) or times[0] < -1.001 or abs(times[-1]) > .001:
        raise ValueError('Expected distinct chronological timestamps in the terminal second, ending at zero')
    for frame in frames:
        if 'views' in frame:
            if set(frame['views']) != set(VIEWS):
                raise ValueError('Three named camera views required')
        elif 'path' not in frame:
            raise ValueError('Frame requires three views or a three-view composite image')


def load_rows(path, schema):
    path = Path(path).resolve()
    rows = json.loads(path.read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError('Expected a nonempty episode list')
    ids = [r['episode_id'] for r in rows]
    if any(not isinstance(e, str) or not e for e in ids) or len(ids) != len(set(ids)):
        raise ValueError('Episode IDs must be unique nonempty strings')
    for row in rows:
        if row['task'] not in schema['action_specs'] or not isinstance(row['instruction'], str) or not row['instruction'].strip():
            raise ValueError('Invalid action or instruction')
        validate_frames(row)
        for frame in row['frames']:
            paths = frame['views'] if 'views' in frame else {'path': frame['path']}
            for key, value in paths.items():
                image_path = Path(value).expanduser()
                image_path = image_path if image_path.is_absolute() else path.parent / image_path
                resolved = str(image_path.resolve(strict=True))
                if 'views' in frame:
                    frame['views'][key] = resolved
                else:
                    frame['path'] = resolved
    return rows


def images(row):
    validate_frames(row)
    from PIL import Image
    output = []
    for frame in row['frames']:
        if 'views' in frame:
            views = []
            for view in VIEWS:
                with Image.open(frame['views'][view]) as image:
                    views.append(image.convert('RGB'))
            if len({im.size for im in views}) != 1:
                raise ValueError('Camera sizes differ')
            width, height = views[0].size
            strip = Image.new('RGB', (width * 3, height))
            for i, image in enumerate(views):
                strip.paste(image, (i * width, 0))
        else:
            with Image.open(frame['path']) as image:
                strip = image.convert('RGB')
            if strip.size != (768, 256):
                raise ValueError('Expected unmodified 768x256 left/right/wrist composite')
        if strip.size != (768, 256):
            raise ValueError('Expected three synchronized 256x256 camera views')
        output.append(strip)
    if len(output) != 6:
        raise ValueError('Six chronological composite images required')
    return output


def task_schema(task, schema):
    spec = schema['action_specs'][task]
    return {'goal': spec['goal'], 'conditions': {
        condition: {'rule': item['rule'], 'definition': schema['condition_semantics'][condition], 'classes': {
            key.split('.', 1)[1]: schema['observations'][key]['description'] for key in item['allowed']}}
        for condition, item in spec['conditions'].items()}}


def messages(row, schema):
    spec = task_schema(row['task'], schema)
    text = ('Evaluate the instruction using only real terminal observations. Inspect the task-specific condition schema. '
            'Determine overall success and the terminal state of each active condition. '
            'Do not infer unobserved history.\n' + json.dumps({'instruction': row['instruction'], 'condition_schema': spec, 'terminal_classes': schema['observations']}, ensure_ascii=False))
    content = [{'type': 'text', 'text': text}]
    for i, image in enumerate(images(row)):
        frame = i
        content += [{'type': 'text', 'text': f'Real F{frame + 1}, left/right/wrist from left to right, {row["frames"][frame]["relative_seconds"]:+.3f}s'},
                    {'type': 'image', 'image': image}]
    content.append({'type': 'text', 'text': 'Is the task successfully completed? Inspect the active conditions.'})
    return [{'role': 'user', 'content': content}]

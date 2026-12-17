"""Convert fixed terminal classes into the diagnosis-guided terminal reward."""


def terminal_reward(task, checks, success, schema):
    spec = schema['action_specs'][task]['conditions']
    indexed = {c['condition_code']: c for c in checks}
    if len(checks) != len(indexed) or indexed.keys() != spec.keys():
        raise ValueError('Active conditions do not match the action schema')
    penalty = 0.0
    for code, item in spec.items():
        key = code + '.' + indexed[code]['observation_code']
        if key not in item['allowed']:
            raise ValueError('Terminal class is invalid for this condition')
        penalty += item['weight'] * schema['observations'][key]['penalty']
    completion = 1.0 - penalty
    if isinstance(success, str) and success in ('SUCCESS', 'FAILURE'):
        binary = int(success == 'SUCCESS')
    elif isinstance(success, (bool, int, float)) and success in (0, 1):
        binary = int(success)
    else:
        raise ValueError('Success must be a binary value or binary decision label')
    if binary not in (0, 1) or not -1e-9 <= completion <= 1 + 1e-9:
        raise ValueError('Invalid binary result or completion score')
    completion = min(1.0, max(0.0, completion))
    lam = schema['binary_weight']
    return {'completion': completion, 'terminal_reward': lam * binary + (1 - lam) * completion}

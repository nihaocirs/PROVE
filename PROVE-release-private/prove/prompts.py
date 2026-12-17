"""PROVE role prompts and the paper's stage-specific input scopes."""
import json

VIEWS = ('left', 'right', 'wrist')

GEN = '''Derive concise, necessary physical postconditions for the instruction.
Use semantic and physical priors to specify the intended completed state.
Return only JSON {"conditions":[{"requirement":"a physical postcondition"}]}.
'''
SCENE = '''Refine the preceding conditions using the instruction, initial scene and target-object appearance reference.
Identify the intended object and scene-dependent target. Remove requirements that do not follow from this task,
including unnecessary changes to fixtures already in the appropriate state. For a relative instruction, encode any
visually supported initial baseline and required direction in the textual conditions. Do not infer an unseen outcome.
Return only JSON {"conditions":[{"requirement":"a physical postcondition"}]}.
'''
GOAL = '''Refine the preceding conditions using the instruction, initial scene, target-object reference and predicted goal.
The generated goal is fallible. Distill only high-level spatial, geometric, placement and support cues into textual
conditions. Preserve instruction-required outcomes when the generated image contains artifacts. Do not require an exact
appearance, position or orientation when other configurations also satisfy the task. Do not judge this execution.
Return only JSON {"conditions":[{"requirement":"a physical postcondition"}]}.
'''
VERIFY = '''Judge the instruction using the supplied fixed physical postconditions and real terminal observations.
Inspect all three views at six ordered terminal timestamps. Every required condition must be positively confirmed.
Judge final placement, release and closure at the terminal state. Use visible transient activation evidence across the
terminal window when appropriate. Occlusion by a nearby gripper alone does not prove continued grasping.
If any required condition is unmet or cannot be confirmed, output FAILURE. Give the primary observable terminal
failure reason, without speculating about unobserved history or future events. Several valid goal configurations may
satisfy the same conditions. Return only JSON {"label":"SUCCESS or FAILURE","reason":"a concise visual reason"}.
'''


def text(value):
    return {'type': 'text', 'text': value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)}


def specification(row, stage, previous=None):
    if stage not in (1, 2, 3) or (stage > 1 and previous is None):
        raise ValueError('Refinement requires the preceding conditions')
    content = [text((GEN, SCENE, GOAL)[stage - 1]), text({'instruction': row['instruction']})]
    if stage > 1:
        content += [text({'previous_conditions': previous}), text('Initial scene'),
                    {'type': 'image', 'image': row['initial_image']},
                    text('Target-object appearance reference'), {'type': 'image', 'image': row['object_reference']}]
    if stage == 3:
        content += [text('Fallible predicted goal, used only to refine the specification'),
                    {'type': 'image', 'image': row['goal_image']}]
    return [{'role': 'user', 'content': content}]


def verification(row, conditions):
    content = [text(VERIFY), text({'instruction': row['instruction'], 'fixed_conditions': conditions})]
    for i, frame in enumerate(row['frames'], 1):
        for view in VIEWS:
            content += [text(f'Real F{i}, view {view}, {frame["relative_seconds"]:+.3f} seconds from termination'),
                        {'type': 'image', 'image': frame['views'][view]}]
    return [{'role': 'user', 'content': content}]

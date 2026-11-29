"""Dispatch skill source through the existing PyRUA-Lean Python Cell tool."""

import ast
import json
import math
from textwrap import indent


SIGNATURES = {'condition': ('robo', 'arguments'), 'execute': ('robo', 'arguments'),
              'verify': ('robo', 'arguments', 'result')}
READ_ONLY = {'state', 'image', 'depth', 'camera_meta', 'back_project', 'back_project_batch',
             'pixel_to_world', 'world_map', 'segment', 'show'}
MOTION = {'move_to', 'move_joints', 'gripper', 'set_gripper', 'move_synchronized'}
BLOCKED = {'open', 'eval', 'exec', 'compile', 'globals', 'locals', 'getattr', 'setattr', 'delattr',
           'vars', 'dir', 'breakpoint', 'input', 'help'}
ROBOT_CONSTANTS = {'OPEN', 'CLOSE', 'KEEP'}


def validate_source(stage, source):
    """Accept one phase function. Require direct, documented robot calls."""
    if not isinstance(source, str) or not source or len(source.encode('utf-8')) > 12_000:
        raise ValueError(f'{stage} requires a nonempty function source of at most 12 KB')
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ValueError(f'Invalid {stage} Python: {exc.msg}') from exc
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError(f'{stage}.py must contain exactly one function definition')
    fn = tree.body[0]
    args = fn.args
    if (fn.name != stage or fn.decorator_list or fn.returns or args.posonlyargs
            or args.kwonlyargs or args.defaults or args.vararg or args.kwarg
            or tuple(arg.arg for arg in args.args) != SIGNATURES[stage]
            or any(arg.annotation for arg in args.args)):
        raise ValueError(f'{stage} must use signature {stage}{SIGNATURES[stage]}')

    robot_calls = READ_ONLY | (MOTION if stage == 'execute' else set())
    allowed_robot_names = set()
    for node in ast.walk(fn):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.While,
                             ast.ClassDef, ast.AsyncFunctionDef, ast.Lambda)) or (
                             isinstance(node, ast.FunctionDef) and node is not fn):
            raise ValueError(f'{stage} uses unsupported syntax {type(node).__name__}')
        if isinstance(node, ast.Attribute):
            if (node.attr.startswith('_') or node.attr in {'done', 'load', 'save', 'fromfile', 'tofile'}
                    or (node.attr == 'terminated' and stage != 'execute')):
                raise ValueError(f'{stage} may only use public observations and skill-level checks')
            if (isinstance(node.value, ast.Name) and node.value.id == 'robo'
                    and node.attr in ROBOT_CONSTANTS and isinstance(node.ctx, ast.Load)):
                allowed_robot_names.add(id(node.value))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            receiver = node.func.value
            if isinstance(receiver, ast.Name) and receiver.id == 'robo':
                if node.func.attr not in robot_calls:
                    raise ValueError(f'{stage} may not call robo.{node.func.attr}')
                if node.func.attr in {'move_to','move_joints','move_synchronized'}:
                    for value in (*node.args,*(kw.value for kw in node.keywords)):
                        if isinstance(value,(ast.List,ast.Tuple)) and len(value.elts)>=3:
                            try:
                                literal = ast.literal_eval(value)
                            except (SyntaxError,ValueError):
                                continue
                            if all(type(item) in (int,float) for item in literal):
                                raise ValueError('Derive motion targets from observations or parameters, not literal poses')
                allowed_robot_names.add(id(receiver))
    for node in ast.walk(fn):
        if isinstance(node, ast.Name):
            if node.id == 'robo' and id(node) not in allowed_robot_names:
                raise ValueError(f'{stage} must use robo through direct public method calls')
            if node.id in BLOCKED or node.id in SIGNATURES or (node.id.startswith('_') and node.id != '_'):
                raise ValueError(f'{stage} may not use {node.id}')
    return source.rstrip()


def _check_arg(value, schema, location='arguments'):
    kind = schema.get('type')
    types = {'object': (dict,), 'array': (list,), 'string': (str,), 'boolean': (bool,),
             'integer': (int,), 'number': (float, int), 'null': (type(None),)}
    if kind not in types or type(value) not in types[kind]:
        raise ValueError(f'{location} must be a supported {kind} value')
    if 'enum' in schema and value not in schema['enum']:
        raise ValueError(f'{location} must be one of the declared values')
    if kind == 'object':
        props = schema.get('properties', {})
        if (any(type(key) is not str for key in value)
                or set(value) - set(props) or set(schema.get('required', [])) - set(value)):
            raise ValueError(f'{location} has missing or unknown keys')
        for key, child in value.items():
            _check_arg(child, props[key], f'{location}.{key}')
    elif kind == 'array':
        if not schema.get('minItems', 0) <= len(value) <= schema.get('maxItems', 32):
            raise ValueError(f'{location} has invalid length')
        for index, item in enumerate(value):
            _check_arg(item, schema['items'], f'{location}[{index}]')
    elif kind in {'integer', 'number'}:
        if not math.isfinite(value) or not schema.get('minimum', -math.inf) <= value <= schema.get('maximum', math.inf):
            raise ValueError(f'{location} is outside the declared range')
    elif kind == 'string' and len(value) > schema.get('maxLength', 256):
        raise ValueError(f'{location} is too long')


def build_skill_cell(sources, schema, arguments, *, local_feedback=False):
    """Build one Cell with local function definitions and validated JSON data."""
    _check_arg(arguments, schema)
    if len(json.dumps(arguments, allow_nan=False).encode('utf-8')) > 4096:
        raise ValueError('Skill arguments exceed 4 KB')
    functions = '\n\n'.join(validate_source(stage, sources[stage]) for stage in SIGNATURES)
    details = ", 'local_result': result" if local_feedback else ''
    body = f'''{functions}

arguments = {arguments!r}
if condition(robo, arguments) is not True:
    return {{'skill_status': 'not_applicable'}}
result = execute(robo, arguments)
verified = verify(robo, arguments, result) is True
return {{'skill_status': 'verified' if verified else 'verification_failed'{details}}}
'''
    return 'def evoreuse_skill(robo):\n' + indent(body, '    ') + '\nevoreuse_skill(robo)\n'


def run_composed_skill(sources, schema, arguments, bindings):
    """Evaluate a validated, pinned Skill inside an already active official Cell."""
    from pyrualean.sandbox import blocked_names

    source = build_skill_cell(sources, schema, arguments, local_feedback=True)
    if blocked_names(source):
        raise ValueError('Skill uses a name blocked by the official PyRUA-Lean sandbox')
    tree = ast.parse(source, filename='<EvoReuse Skill>')
    tree.body.pop()  # The official outer Cell handles the returned value.
    namespace = dict(bindings)
    exec(compile(tree, '<EvoReuse Skill>', 'exec'), namespace)
    feedback = namespace['evoreuse_skill'](bindings['robo'])
    if 'local_result' in feedback:
        try:
            encoded = json.dumps(feedback['local_result'], allow_nan=False)
        except (TypeError, ValueError, RecursionError):
            feedback.pop('local_result')
        else:
            if len(encoded) <= 2048:
                feedback['local_result'] = json.loads(encoded)
            else:
                feedback.pop('local_result')
    return feedback


def skill_status(feedback):
    """Interpret just the generated wrapper's trailing result."""
    if 'episode_finished' in feedback:
        return 'episode_finished'
    if 'error' in feedback or 'exception' in feedback:
        return 'execution_error'
    try:
        value = ast.literal_eval(feedback.get('value') or 'None')
    except (ValueError, SyntaxError):
        return 'execution_error'
    if isinstance(value, dict) and value.get('skill_status') in {
        'not_applicable', 'verified', 'verification_failed', 'refused', 'execution_error',
    }:
        return value['skill_status']
    return 'execution_error'


def execute_skill(toolkit, sources, schema, arguments):
    """Use the toolkit normal entry point, including sandbox, budget and ledger."""
    if toolkit.arm != 'cells':
        raise ValueError('Executable skills require the official Cell mode')
    return toolkit.execute_tool('python', {'code': build_skill_cell(sources, schema, arguments)})

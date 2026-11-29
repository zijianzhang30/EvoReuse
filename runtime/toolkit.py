"""Extend the V0 MCP surface with small verified skill tools."""

import json
import time

from EvoReuse.retrieval import inspect_skill, search_skills
from EvoReuse.runtime.skill_cell import SIGNATURES, execute_skill, run_composed_skill, skill_status


def _tool(name, description, **fields):
    return {'name': name, 'description': description, 'input_schema': {
        'type': 'object', 'properties': fields, 'required': list(fields), 'additionalProperties': False,
    }}


SKILL_ID = {'type': 'string', 'description': 'ID of a verified skill in the episode snapshot'}
SEARCH = _tool('search_skills', 'Find small verified skill descriptions relevant to this query.',
               query={'type': 'string'})
INSPECT = _tool('inspect_skill', 'Read one verified skill’s applicability, notes, and argument schema.',
                skill_id=SKILL_ID)
RUN = _tool('run_skill', 'Execute one verified skill using a normal sandboxed Python Cell.',
            skill_id=SKILL_ID, arguments={'type': 'object'})
SKILL_TOOLS = {tool['name']: tool for tool in (SEARCH, INSPECT, RUN)}
EXTERNAL_SKILL_CELL = '# EvoReuse external Skill invocation\n'
COMPOSITION_MODES = {'A': 'baseline', 'B': 'mcp', 'C': 'inline'}


def skill_sources(skill):
    return {stage: skill.read(stage+'.py') for stage in SIGNATURES}


def _public_skill(skill):
    return {**skill.as_dict(), 'arguments': skill.arguments, 'notes': skill.notes}


def prompt_addendum(arm, snapshot):
    if arm == 'A':
        return ''
    if arm == 'B':
        cards = [_public_skill(snapshot.get(summary.skill_id)) for summary in snapshot.skills]
        return ('\n\n# Verified text skill experience\n\nUse as context only. Write your own Python Cells.\n'
                + json.dumps(cards, ensure_ascii=False))
    guidance = ('\n\n# Verified skills\n\nUse `inspect_skill(skill_id)` for the argument schema and applicability. '
                '`run_skill(skill_id, arguments)` runs its guarded Cell and returns a skill-level result. '
                'Check the ordinary robot feedback before continuing. Budget is shared with ordinary Python Cells. ')
    if arm == 'C':
        return guidance+'Available verified summaries\n'+json.dumps([s.as_dict() for s in snapshot.skills],ensure_ascii=False)
    if arm == 'D':
        return guidance+'Use `search_skills(query)` when you need a verified skill. Describe the next subgoal.'
    raise ValueError(f'Unknown study arm {arm}')


def skill_use_prompt(arm, snapshot, recommended_skill_id):
    if arm == 'A':
        return ''
    guidance = prompt_addendum('D',snapshot) + (
        '\nIf you decide to skip a retrieved or recommended skill, you can print one short observable reason '
        'prefixed with `Skill decision:` during an ordinary Python Cell. Continue the task without spending '
        'an extra tool call just to log a reason. You may decline any skill.'
    )
    if arm == 'B':
        return guidance
    skill = snapshot.get(recommended_skill_id)
    return guidance + (
        f'\nRecommended for the cap-separation stage: `{skill.skill_id}`. {skill.description}\n'
        'Inspect the skill when both arms hold the two parts and a short axial pull is appropriate. '
        'This version uses a horizontal pull and requires visible landmarks on the moving part, '
        'the braced part, and the support. '
        'Check its prerequisites using recent public observations. Decide whether to call it, adapt the '
        'arguments, or continue with ordinary Cells. The recommendation does not supply a grasp or pixel coordinates.'
    )


def composition_prompt(mode, snapshot, skill_id):
    if mode == 'baseline':
        return ''
    card = json.dumps(_public_skill(snapshot.get(skill_id)), ensure_ascii=False)
    invocation = ('Call the standalone MCP tool `run_skill(skill_id, arguments)`.' if mode == 'mcp' else
                  'Call `run_skill(skill_id, arguments)` inside an ordinary Python Cell. '
                  'The call returns a small dictionary that the rest of the Cell can use.')
    return ('\n\n# Verified skill\n\n' + card + '\n' + invocation + '\n'
            'Use the public observations to decide when its physical prerequisites are satisfied. '
            'You can skip the skill or continue with ordinary Cells as needed. '
            'Skill primitives use the shared robot budget and safety checks. '
            'Local skill verification and whole-task scoring are separate. If you skip the skill, '
            'you can print a brief `Skill decision:` reason in an ordinary Cell.')


def make_toolkit(baseline_toolkit, result_type, arm, snapshot, *, diagnose=False,
                 composition_mode=None, composition_skill_id=None):
    """Create a per-episode subclass. The official MCP transport remains unchanged."""
    if arm not in ('C','D'):
        return baseline_toolkit
    allowed = {'inspect_skill', 'run_skill'} | ({'search_skills'} if arm == 'D' else set())
    if composition_mode == 'inline':
        allowed.remove('run_skill')

    class SkillToolkit(baseline_toolkit):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.skill_log = self.workspace.parent/'skill_events.jsonl'
            if composition_mode:
                self._skill_binding = {key: self._globals[key] for key in (
                    '__name__', '__builtins__', 'robo', 'math', 'np', 'numpy', 'display', 'log',
                ) if key in self._globals}
                self._skill_invocations = 0
                if composition_mode == 'inline':
                    self._globals['run_skill'] = self._run_composed_skill

        def get_tools_spec(self):
            return [*super().get_tools_spec(), *(spec for name,spec in SKILL_TOOLS.items() if name in allowed)]

        def execute_tool(self, name, input_dict):
            if name not in SKILL_TOOLS:
                feedback = super().execute_tool(name,input_dict)
                if (diagnose or composition_mode) and name == 'python':
                    for line in str(feedback.result.get('stdout','')).splitlines():
                        if line.lower().startswith('skill decision:'):
                            self._log({'event':'skill_decision','status':'reported',
                                       'reason':line[len('skill decision:'):].strip()[:360],
                                       'snapshot_sha256':snapshot.sha256})
                return feedback
            if name == 'run_skill' and composition_mode:
                if composition_mode != 'mcp':
                    return result_type({'error': 'Call run_skill from an ordinary Python Cell'})
                return self._external_skill(input_dict)
            started = time.perf_counter()
            if not isinstance(input_dict, dict):
                input_dict = {}
            record = {'event': name, 'snapshot_sha256': snapshot.sha256}
            try:
                if name not in allowed:
                    raise ValueError(f'{name} is not available in this study arm')
                if set(input_dict) != set(SKILL_TOOLS[name]['input_schema']['required']):
                    raise ValueError(f'{name} received incorrect arguments')
                if name == 'search_skills':
                    query = input_dict['query']
                    if not isinstance(query,str) or not query.strip() or len(query)>256:
                        raise ValueError('Use a nonempty search query of at most 256 characters')
                    candidates = search_skills(snapshot,query)
                    record.update(query=query,returned_ids=[s['skill_id'] for s in candidates],status='ok')
                    return result_type({'skills':candidates})
                identifier = input_dict['skill_id']
                if not isinstance(identifier,str) or len(identifier)>80:
                    raise ValueError('Invalid skill ID')
                record['skill_id'] = identifier
                skill = inspect_skill(snapshot,identifier)
                record['skill_sha256'] = skill.sha256
                if name == 'inspect_skill':
                    record['status'] = 'ok'
                    return result_type(_public_skill(skill))
                # The V0 toolkit owns its sandbox and non-reentrant lock. Enter through python once.
                before = self.robo._backend.host.decisions
                feedback = execute_skill(self,skill_sources(skill),skill.arguments,input_dict['arguments'])
                status = skill_status(feedback.result)
                record.update(status=status,decision_delta=self.robo._backend.host.decisions-before)
                if diagnose:
                    record['arguments'] = input_dict['arguments']
                return result_type({'skill_id':identifier,'skill_status':status,**feedback.result},feedback.images)
            except (ValueError,KeyError,TypeError,OSError) as exc:
                record.update(status='refused',reason=str(exc)[:360])
                return result_type({'error':str(exc)[:360]})
            finally:
                record['elapsed_s'] = time.perf_counter()-started
                self._log(record)

        def _log(self, record):
            with self.skill_log.open('a',encoding='utf-8') as log:
                log.write(json.dumps(record,ensure_ascii=False)+'\n')

        def _skill_record(self, identifier):
            record = {'event': 'run_skill', 'channel': composition_mode, 'cell_index': None,
                      'snapshot_sha256': snapshot.sha256, 'decision_delta': 0}
            if type(identifier) is str and len(identifier) <= 80:
                record['skill_id'] = identifier
            return record

        def _external_skill(self, input_dict):
            from EvoReuse.runtime.skill_cell import _check_arg

            started = time.perf_counter()
            identifier = input_dict.get('skill_id') if type(input_dict) is dict else None
            record = self._skill_record(identifier)
            try:
                if type(input_dict) is not dict or set(input_dict) != {'skill_id', 'arguments'}:
                    raise ValueError('run_skill requires skill_id and arguments')
                if type(identifier) is not str or identifier != composition_skill_id:
                    raise ValueError('Unknown skill in this study')
                arguments = input_dict['arguments']
                _check_arg(arguments, snapshot.get(identifier).arguments)
                source = EXTERNAL_SKILL_CELL + f'run_skill({identifier!r}, {arguments!r})\n'
            except (ValueError, KeyError, TypeError) as exc:
                record.update(status='refused', reason=str(exc)[:360], elapsed_s=time.perf_counter()-started)
                self._log(record)
                return result_type({'error': record['reason']})
            missing = object()
            prior = self._globals.get('run_skill', missing)
            invocations = self._skill_invocations
            self._globals['run_skill'] = self._run_composed_skill
            try:
                feedback = super().execute_tool('python', {'code': source})
            finally:
                if prior is missing:
                    self._globals.pop('run_skill', None)
                else:
                    self._globals['run_skill'] = prior
            status = skill_status(feedback.result)
            if self._skill_invocations == invocations:
                record.update(status=status, reason='Official Cell stopped before entering the Skill',
                              elapsed_s=time.perf_counter()-started)
                self._log(record)
            return result_type({'skill_id': identifier, 'skill_status': status, **feedback.result}, feedback.images)

        def _run_composed_skill(self, skill_id, arguments):
            from pyrualean._backend import EpisodeFinished

            self._skill_invocations += 1
            started = time.perf_counter()
            host = self.robo._backend.host
            before = host.decisions
            record = self._skill_record(skill_id)
            record['cell_index'] = self._cell_index
            try:
                if type(skill_id) is not str or skill_id != composition_skill_id:
                    raise ValueError('Unknown skill in this study')
                skill = snapshot.get(skill_id)
                record['skill_sha256'] = skill.sha256
                feedback = run_composed_skill(skill_sources(skill), skill.arguments, arguments, self._skill_binding)
                record['status'] = feedback['skill_status']
                if 'local_result' in feedback:
                    record['local_result'] = feedback['local_result']
                return feedback
            except EpisodeFinished:
                record['status'] = 'episode_finished'
                raise
            except (ValueError, KeyError, TypeError) as exc:
                record['status'] = 'execution_error' if host.decisions > before else 'refused'
                record['reason'] = str(exc)[:360]
                return {'skill_status': record['status'], 'error': record['reason']}
            except Exception as exc:
                record.update(status='execution_error', reason=f'{type(exc).__name__}: {exc}'[:360])
                raise
            finally:
                record.update(decision_delta=host.decisions-before, elapsed_s=time.perf_counter()-started)
                self._log(record)

    return SkillToolkit

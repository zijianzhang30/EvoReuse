import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from EvoReuse.adapters.mock import MockAdapter
from EvoReuse.runtime.skill_cell import build_skill_cell, validate_source
from EvoReuse.runtime.toolkit import make_toolkit, prompt_addendum
from EvoReuse.skills.library import Library, SkillSummary, Snapshot
from EvoReuse.verification.smoke import _candidate


class DispatchTest(unittest.TestCase):
    def test_mcp_and_inline_share_verified_logic_without_reentering_the_cell(self):
        from pyrualean.arms import ArmResult, ArmToolkit

        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root/'source'
            _candidate(source, 'mock_move', 'a'*64)
            skill = Library(root/'library').add_candidate(source)

            class FixtureSnapshot:
                sha256 = 'c'*64

                def get(self, identifier):
                    self_id = skill.skill_id
                    if identifier != self_id:
                        raise KeyError(identifier)
                    return skill

            ids = {'skill_id': skill.skill_id, 'arguments': {'arm': 'right', 'dx_m': 0.01}}
            case = {'task_id': 'synthetic', 'layout_id': 'test', 'witness': {'kind': 'relative_tcp_delta',
                    'arm': 'right', 'delta_xyz_m': [0.01, 0, 0], 'tolerance_m': 0.001, 'max_actions': 3}}
            for mode in ('mcp', 'inline'):
                home = root/mode
                cls = make_toolkit(ArmToolkit, ArmResult, 'D', FixtureSnapshot(),
                                   composition_mode=mode, composition_skill_id=skill.skill_id)
                with MockAdapter().open(case, home/'setup') as episode:
                    class TestHost:
                        @property
                        def decisions(self):
                            return len(episode.backend.commands)

                    episode.backend.host = TestHost()
                    tools = cls(episode.toolkit.robo, arm='cells', workspace=home/'workspace')
                    if mode == 'mcp':
                        self.assertNotIn('run_skill', tools._globals)
                        self.assertIn('run_skill', [spec['name'] for spec in tools.get_tools_spec()])
                        result = tools.execute_tool('run_skill', ids).result
                        self.assertEqual(result['skill_status'], 'verified')
                        self.assertNotIn('run_skill', tools._globals)
                    else:
                        self.assertNotIn('run_skill', [spec['name'] for spec in tools.get_tools_spec()])
                        call = f"run_skill({skill.skill_id!r}, {ids['arguments']!r})"
                        source = f'first = {call}\nsecond = {call}\n(first, second)'
                        result = tools.execute_tool('python', {'code': source}).result
                        self.assertEqual(result['value'].count("'skill_status': 'verified'"), 2)
                        self.assertEqual((home/'workspace/cell_001.py').read_text(), source)
                        self.assertEqual(tools.execute_tool('python', {'code': "second['skill_status']"}).result['value'], "'verified'")
                    rows = [json.loads(line) for line in (home/'skill_events.jsonl').read_text().splitlines()]
                    self.assertEqual(len(rows), 1 if mode == 'mcp' else 2)
                    self.assertTrue(all((row['channel'], row['cell_index'], row['decision_delta'], row['status'])
                                        == (mode, 1, 1, 'verified') for row in rows))
            self.assertIs(make_toolkit(ArmToolkit, ArmResult, 'A', FixtureSnapshot(),
                                       composition_mode='baseline', composition_skill_id=skill.skill_id), ArmToolkit)

    def test_formal_arms_and_guarded_dispatch(self):
        from pyrualean.arms import ArmResult, ArmToolkit

        with TemporaryDirectory() as temp:
            root = Path(temp)
            pkg = root/'source'
            _candidate(pkg,'mock_move','a'*64)
            skill = Library(root/'library').add_candidate(pkg)

            class FixtureSnapshot(Snapshot):
                def get(self, skill_id):
                    if skill_id != skill.skill_id:
                        raise KeyError(skill_id)
                    return skill

            snapshot = FixtureSnapshot(root,'c'*64,(SkillSummary(skill.skill_id,skill.description,
                                                                 skill.tags,skill.sha256),),('d'*64,))
            self.assertEqual(prompt_addendum('A',snapshot),'')
            self.assertNotIn('run_skill',prompt_addendum('B',snapshot))
            self.assertIn('mock_move',prompt_addendum('C',snapshot))
            self.assertNotIn('mock_move',prompt_addendum('D',snapshot))
            self.assertNotIn('def execute',prompt_addendum('B',snapshot))
            cls = make_toolkit(ArmToolkit,ArmResult,'D',snapshot)
            case = {'task_id':'synthetic','layout_id':'test','witness':{'kind':'relative_tcp_delta','arm':'right',
                    'delta_xyz_m':[0.01,0,0],'tolerance_m':0.001,'max_actions':1}}
            with MockAdapter().open(case,root/'setup') as episode:
                class TestHost:
                    @property
                    def decisions(self):
                        return len(episode.backend.commands)
                episode.backend.host=TestHost()
                tools=cls(episode.toolkit.robo,arm='cells',workspace=root/'workspace')
                search=tools.execute_tool('search_skills',{'query':'tcp action'}).result
                self.assertEqual(search['skills'][0]['skill_id'],'mock_move')
                inspected=tools.execute_tool('inspect_skill',{'skill_id':'mock_move'}).result
                self.assertIn('arguments',inspected)
                self.assertNotIn('execute.py',json.dumps(inspected))
                result=tools.execute_tool('run_skill',{'skill_id':'mock_move','arguments':{'arm':'right','dx_m':0.01}}).result
                self.assertEqual(result['skill_status'],'verified')
                refused=tools.execute_tool('run_skill',{'skill_id':'mock_move','arguments':{'arm':'right','dx_m':0.9}}).result
                self.assertIn('error',refused)
                self.assertEqual(len(episode.backend.commands),1)
                events=[json.loads(line) for line in (root/'skill_events.jsonl').read_text().splitlines()]
                self.assertEqual([e['status'] for e in events],['ok','ok','verified','refused'])

    def test_checker_cannot_move_or_read_native_score(self):
        for source in ('def verify(robo, arguments, result):\n    return robo.move_to((0,1,2))',
                       'def verify(robo, arguments, result):\n    return robo.done'):
            with self.assertRaises(ValueError):
                validate_source('verify',source)

    def test_discard_name_and_private_names(self):
        source = 'def execute(robo, arguments):\n    _, mark = (0, 1)\n    return mark'
        self.assertEqual(validate_source('execute', source), source)
        with self.assertRaises(ValueError):
            validate_source('execute', source.replace('_, mark', '_private, mark'))

    def test_literal_pose_and_argument_injection_are_refused(self):
        with self.assertRaises(ValueError):
            validate_source('execute','def execute(robo, arguments):\n    return robo.move_to((0,1,2))')
        schema={'type':'object','properties':{'arm':{'type':'string','enum':['left','right']}},'required':['arm']}
        with self.assertRaises(ValueError):
            build_skill_cell({},schema,{'arm':'right\nrobo.move_to((0,1,2))'})


if __name__ == '__main__':
    unittest.main()

"""Exercise discovery and official Cell dispatch against a real frozen snapshot on CPU."""

import argparse
import json
from pathlib import Path

from pyrualean.arms import ArmResult, ArmToolkit

from EvoReuse.adapters.mock import MockAdapter
from EvoReuse.runtime.toolkit import make_toolkit
from EvoReuse.skills.library import load_snapshot


def run(snapshot_path, plan_path, output):
    snapshot = load_snapshot(snapshot_path)
    plan = json.loads(plan_path.read_text())
    case = plan['dev']
    output.mkdir(parents=True, exist_ok=False)

    with MockAdapter().open(case,output/'adapter_workspace') as adapter:
        class DecisionCounter:
            @property
            def decisions(self):
                return len(adapter.backend.commands)

        adapter.backend.host = DecisionCounter()
        toolkit = make_toolkit(ArmToolkit,ArmResult,'D',snapshot)(
            adapter.toolkit.robo,arm='cells',workspace=output/'workspace',images='on-demand',feedback='rich',
        )
        found = toolkit.execute_tool('search_skills',{'query':'relative TCP motion'}).result['skills']
        if not found:
            raise RuntimeError('Frozen snapshot search has no matching verified skill')
        skill_id = found[0]['skill_id']
        inspected = toolkit.execute_tool('inspect_skill',{'skill_id':skill_id}).result
        feedback = toolkit.execute_tool('run_skill',{'skill_id':skill_id,'arguments':case['arguments']}).result
        witness,trace = adapter.collect()
        if (feedback.get('skill_status')!='verified' or not all(witness['checks'].values())
                or len(toolkit.turns)!=1 or toolkit.sandbox_flags):
            raise RuntimeError(f'Published skill dispatch failed: {feedback}')
    summary = {'evidence_kind':'synthetic_dispatch_only','snapshot_sha256':snapshot.sha256,
               'skill_id':skill_id,'search_candidates':found,'inspected_argument_names':sorted(inspected['arguments']['properties']),
               'skill_status':feedback['skill_status'],'python_cells':len(toolkit.turns),'independent_witness':witness,
               'trace':trace}
    (output/'dispatch_result.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot',required=True,type=Path)
    parser.add_argument('--plan',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    print(json.dumps(run(args.snapshot,args.plan,args.out),ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()

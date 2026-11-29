"""Launch just one registered case and arm through the frozen V0 launcher."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import tomllib

from EvoReuse.experiments.study import ACQUISITION_LAYOUTS, ARMS, NATIVE_LAYOUT_VARIANTS, arm_snapshot, get_case


V0_LAUNCHER_SHA256 = '6cee2922b0162662f7e7fa37fdf849ae3e478b3ef3aa81a3156dc7ef98a53297'
V0_LAYOUT_SUFFIX = {
    'L1-03': '',
    'L2-01': '_marker_payload',
    'L2-02': '',
    'L2-06': '',
    'L3-01': '_gravity_on',
    'L3-02': '',
    'L3-03': '',
    'L3-04': '_gravity_on',
}


def _native_layout(case, wall_budget):
    """Check the task, layout and process budget supported by the locked shell launcher."""
    task, seed, layout = case['task_id'], case['seed'], case['layout_id']
    if task not in V0_LAYOUT_SUFFIX:
        raise ValueError(f'Frozen V0 launcher does not support task {task!r}')
    process_wall_budget = 18120 if task == 'L3-03' else 5400
    if wall_budget != process_wall_budget:
        raise ValueError(f'Frozen V0 launcher uses a {process_wall_budget}s process budget for {task}')
    default_layout = f'seed{seed}{V0_LAYOUT_SUFFIX[task]}'
    if layout in ('baseline', default_layout) or (task == 'L2-01' and layout in ACQUISITION_LAYOUTS):
        return None
    if layout in NATIVE_LAYOUT_VARIANTS and task == NATIVE_LAYOUT_VARIANTS[layout][0]:
        return None  # The EvoReuse runner selects this existing native variant.
    if task == 'L2-02' and layout in ('l2_p01', f'l2_p01_seed{seed}'):
        return 'l2_p01'
    raise ValueError(f'Frozen V0 launcher does not support layout {layout!r} for {task} seed {seed}')


def _account_profile(path):
    account = path.resolve()
    if not account.is_dir():
        raise ValueError('Use an existing Codex account profile directory')
    config = account/'config.toml'
    if config.is_file():
        with config.open('rb') as source:
            settings = tomllib.load(source)
        if any(server.get('enabled', True) for server in settings.get('mcp_servers', {}).values()):
            raise ValueError('Use a Codex account profile without active MCP servers')
    return account


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',required=True,type=Path)
    parser.add_argument('--plan-sha256',required=True)
    parser.add_argument('--snapshot',type=Path)
    parser.add_argument('--case',required=True)
    parser.add_argument('--arm',required=True,choices=ARMS)
    parser.add_argument('--run-id',required=True)
    parser.add_argument('--gpu',required=True,type=int)
    parser.add_argument('--codex-home',required=True,type=Path)
    args = parser.parse_args()

    project = Path(__file__).resolve().parents[1]
    shared = project.parent
    lean = shared/'pyrua_lean'
    v0 = lean/'versions/pyrualean-r5-api-v0'
    plan, case = get_case(args.plan,args.plan_sha256,args.case)
    if args.arm not in plan['arms']:
        parser.error('The selected arm is outside the registered plan')
    native_layout = _native_layout(case,plan['budget']['process_wall_s'])
    snapshot = arm_snapshot(plan, args.arm, args.snapshot)
    launcher = v0/'run_episode.sh'
    if sha256(launcher.read_bytes()).hexdigest() != V0_LAUNCHER_SHA256:
        raise ValueError('Frozen V0 shell launcher fingerprint mismatch')
    account_profile = _account_profile(args.codex_home)
    env = os.environ.copy()
    for key in ('EVO_VERIFY_PLAN','EVO_OBJECT_PLAN','EVO_ACQ_VERIFY_PLAN','EVO_SNAPSHOT',
                'PYRUALEAN_FIXED_PROGRAM','PYRUALEAN_SKILL_FILE',
                'PYRUALEAN_USE_REMAINING_BUDGET','PYRUALEAN_LAYOUT','PYRUALEAN_UPSTREAM',
                'PYRUALEAN_BASE_URL','OPENAI_BASE_URL','PYRUALEAN_API_KEY_ENV','OPENAI_API_KEY','CODEX_API_KEY',
                'CODEX_ACCESS_TOKEN','OPENAI_IDENTITY_TOKEN_FILE','OPENAI_IDENTITY_CLIENT_ID',
                'CODEX_AUTO_COMPACT_TOKEN_LIMIT'):
        env.pop(key,None)
    env.update(EVO_ARM=args.arm,EVO_STUDY=str(args.plan.resolve()),EVO_STUDY_SHA256=args.plan_sha256,
               EVO_CASE_ID=args.case,EVO_V0_ROOT=str(v0),
               PYRUALEAN_JOB_ROOT=str(project),PYRUALEAN_R5_SOURCE_DIR=str(project/'runtime'),
               PYRUALEAN_CODEX_HOME=str(account_profile),
               PYRUALEAN_CODEX_BIN=str(lean/'deps/codex-0.171.0/node_modules/.bin/codex'),
               PYRUALEAN_RUNTIME='codex',PYRUALEAN_MODEL=plan['model'],PYRUALEAN_REASONING=plan['reasoning_effort'],
               PYRUALEAN_ROBOT_TOOL_ONLY='1',PYRUALEAN_SEED=str(case['seed']),
               PYRUALEAN_MAX_DECISIONS=str(plan['budget']['motion_decisions']),
               PYRUALEAN_SAM3_PYTHON=str(shared/'pyrualean-baseline/envs/policy/bin/python'),
               PYRUALEAN_SAM3_CHECKPOINT=str(shared/'pyrualean-baseline/checkpoints/sam3.pt'))
    if snapshot is not None:
        env['EVO_SNAPSHOT'] = str(snapshot.path.resolve())
    if native_layout is not None:
        env['PYRUALEAN_LAYOUT'] = native_layout
    os.execvpe('bash',['bash',str(launcher),case['task_id'],f'{args.run_id}_{args.arm}',str(args.gpu)],env)


if __name__ == '__main__':
    main()

"""Send held-out L2-01 cases to the ordinary launcher with a reset-only entry point."""

from hashlib import sha256
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from EvoReuse.experiments import launch, marker_scaling_layouts
from EvoReuse.experiments.study import get_case


ENTRYPOINT = Path(__file__).resolve().parent / 'marker_scaling_entrypoint'


def design_sha256():
    files = (Path(__file__), Path(marker_scaling_layouts.__file__), ENTRYPOINT/'run_pyrualean_r5.py')
    source = {file.name: sha256(file.read_bytes()).hexdigest() for file in files}
    return sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()


def heldout_case(path, sha, case_id):
    plan, case = get_case(Path(path), sha, case_id)
    if (plan.get('scope') != 'heldout' or plan.get('layout_code_sha256') != design_sha256()
            or case['task_id'] != 'L2-01' or case['layout_id'] not in marker_scaling_layouts.HELDOUT_LAYOUTS):
        raise ValueError('Expected a pre-registered L2-01 scaling holdout')
    return case


def main():
    def native_layout(case, wall_budget):
        return launch_native_layout({**case, 'layout_id': 'baseline'}, wall_budget)

    def execvpe(file, argv, env):
        heldout_case(env['EVO_STUDY'], env['EVO_STUDY_SHA256'], env['EVO_CASE_ID'])
        env['PYRUALEAN_R5_SOURCE_DIR'] = str(ENTRYPOINT)
        os.execvpe(file, argv, env)

    launch_native_layout = launch._native_layout
    with patch.object(launch, '_native_layout', native_layout), patch.object(
        launch, 'os', SimpleNamespace(environ=os.environ, execvpe=execvpe),
    ):
        launch.main()


if __name__ == '__main__':
    main()

"""Apply the registered native reset in both arms before entering the unchanged runner."""

import os
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from EvoReuse.experiments.marker_scaling_launch import heldout_case
from EvoReuse.experiments.marker_scaling_layouts import use_layout
from EvoReuse.runtime import run_pyrualean_r5 as runner


def main():
    case = heldout_case(os.environ['EVO_STUDY'], os.environ['EVO_STUDY_SHA256'], os.environ['EVO_CASE_ID'])
    frozen = runner.load_v0(Path(os.environ['EVO_V0_ROOT']).resolve())
    with use_layout(frozen.resolve_task, case['layout_id']) as resolve:
        with patch.object(frozen, 'resolve_task', resolve), patch.object(runner, 'load_v0', return_value=frozen):
            runner.main()


if __name__ == '__main__':
    main()

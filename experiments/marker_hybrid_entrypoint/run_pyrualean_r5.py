"""Use the frozen launcher and native EpisodeHost for the isolated hybrid experiment."""

import os
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from EvoReuse.experiments.marker_hybrid_trial import run_trial
from EvoReuse.experiments.marker_scaling_layouts import use_layout
from EvoReuse.runtime.run_pyrualean_r5 import load_v0


def main():
    plan = Path(os.environ['EVO_HYBRID_DEVELOPMENT_PLAN']).resolve()
    v0 = load_v0(Path(os.environ['EVO_V0_ROOT']).resolve())

    def local_trial(args, toolkit, backend, workspace, prompt, images, deadline):
        return run_trial(args, toolkit, backend, plan)

    with use_layout(v0.resolve_task, 'l2_01_p01') as resolve:
        with patch.object(v0, 'resolve_task', resolve), patch.object(v0, 'run_model', local_trial):
            v0.main()


if __name__ == '__main__':
    main()

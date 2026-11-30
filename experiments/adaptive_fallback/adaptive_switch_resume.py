"""Resume only the case blocked before launch by the shared trial log name."""

from pathlib import Path
import sys

from cross_task_run import launch, read, require_proxy, save


def main(study, task):
    require_proxy()
    pilot = read(study / "adaptive_pilot.json")
    issue = pilot["errors"].get(task, "")
    if "File exists" not in issue or "evo_cross_20261130_r00_v2_B.log" not in issue or task in pilot["results"]:
        raise ValueError("This repair requires the archived pre-launch trial log collision")
    episode = study / "episodes" / f"{task}_evo_cross_20261130_r00_v2_B"
    if episode.exists():
        raise FileExistsError(episode)
    result_path = study / f"resume_{task}.json"
    if result_path.exists():
        raise FileExistsError(result_path)
    plan = read(study / "plan.json")
    settings = plan["tasks"][task]
    state = {"state": "running", "task": task, "prelaunch_error": issue}
    save(result_path, state)
    try:
        row = launch(study, plan, task, settings["cases"][0], settings["version"],
                     settings["receipt_sha256"], "B", settings["gpu"])
        layers = read(episode / "layers.json")
        row.update(final_online_count=layers["final_online_count"], final_public_status=layers["final_public_status"])
        state.update(state="finished", result=row)
    except Exception as error:
        state.update(state="finished_with_errors", error=str(error))
        raise
    finally:
        save(result_path, state)


if __name__ == "__main__":
    study = Path(__file__).resolve().parent
    sys.path.insert(0, str(study.parents[2]))
    main(study, "L3-01")

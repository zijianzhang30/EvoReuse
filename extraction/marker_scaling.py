"""Extract unrestricted L2-01 skill candidates from ten completed V0 episodes."""

import argparse
import json
from pathlib import Path

from EvoReuse.analysis.bottleneck import _load_manifest
from EvoReuse.runtime.skill_cell import BLOCKED, _check_arg
from EvoReuse.skills.library import Library

from .marker_packet import build_cohort
from .propose import PROMPT, SKILL_PROPOSAL, TEXT, TEXTS, _object, _schema, digest, extract_with_codex, write_candidate


MODEL = 'gpt-6.2-sol'
EFFORT = 'xhigh'
COHORT_SIZE = 10
METRICS = ('description', 'reached_episodes', 'first_failed_episodes', 'repeat_decisions',
           'first_failure_fraction', 'normalized_repeat_cost')
EXECUTION_COST = ('tool_wall_s_observed', 'repeat_tool_wall_s_observed')
_CITATION = 'Cite relevant Cells from both outcomes, especially the evidence immediately before and after contact.'
VALIDATION = _object(physical_precondition=TEXT, expected_change=TEXT, stage=TEXT, observable_evidence=TEXT,
                     proposed_arguments_json={'type': ['string', 'null']}, parameters_from_developer_frame=TEXTS)
RESPONSE_SCHEMA = _object(candidates={'type': 'array', 'items': _object(**SKILL_PROPOSAL['properties'],
                                                                       validation=VALIDATION)})
INSTRUCTIONS = (
    'Review all ten development traces and propose all distinct physical manipulation skills justified by the evidence. '
    'Choose the number and types yourself. If no executable physical skill is supported, return an empty candidate list. '
    'Avoid duplicate variants and avoid dividing one meaningful physical skill into tiny motions. '
    'The aggregate phase metrics are fallible context for judging the potential value of a candidate. '
    'No phase is required or excluded. A skill may combine several stages when they form one coherent physical capability. '
    'Use distinct skill identifiers. Infer parameters from live public observations when possible. '
    'Declare typed arguments only when they are needed from the caller.\n'
    + PROMPT.split('\n', 1)[1].replace(
        'A skill should be a useful stage smaller than the whole task. ', ''
    ).replace(
        _CITATION, 'Cite the exact relevant development Cells and contrast their outcomes wherever available. '
        'Distinguish corroborated observations from hypotheses when the evidence has limited outcome diversity.'
    ) + '\nSkill source must avoid these blocked names: ' + ', '.join(sorted(BLOCKED)) + '. '
    'No private attributes or names starting with an underscore except the discard variable _. '
    'Use direct public result fields. Each source must be no larger than 12 KB. '
    'L2-01 does not support move_synchronized. Sequence the arms using native public actions. '
    'Optional robo.world_map(camera="overview") returns visible world XYZ in metres per pixel with NaN for invalid depth. '
    'Optional robo.segment(text_prompt="...", camera="overview") or robo.segment(point=(row, col), camera="overview") '
    'runs SAM3 on the live public RGB frame. Supply exactly one prompt type and check found before using centroid. '
    'The result has found, centroid, area_px, score, box and camera. A raw mask is unavailable.\n'
    'For each candidate, describe what should be physically true before verification. Quantify the expected change '
    'in the object or object-to-reference relation using units and a positive acceptance threshold wherever meaningful. '
    'Explain how an independent observer could measure it from public observations and distinguish it from TCP motion, '
    'aperture, or reported controller completion alone. '
    'Name the physical stage freely, or use acquire_body, lift_assembly, establish_dual_grasp or separate_cap '
    'if it matches. In proposed_arguments_json give a JSON object encoded as a string with any sensible known '
    'argument values inside their declared bounds, or null if unsupported. Use {} for a parameterless call. '
    'List the remaining parameters that the verifier must derive from a fresh development frame. '
    'Do not invent scene-specific coordinates or witness pixels.\n'
)


def prepare_packet(manifest, bottleneck_report, archive_root):
    """Bind the packet to the entire, exclusively V0 development cohort."""
    source, source_sha = _load_manifest(manifest)
    entries = source['episodes']
    if len(entries) != COHORT_SIZE or any(row['arm'] != 'A' for row in entries):
        raise ValueError('Supply exactly ten completed unassisted development episodes')

    report_raw = bottleneck_report.read_bytes()
    report = json.loads(report_raw)
    if ((report.get('schema_version'), report.get('kind')) != (1, 'l2-01-bottleneck-analysis')
            or report.get('source_manifest_sha256') != source_sha
            or set(report['primary_episode_ids']) != {row['episode_id'] for row in entries}
            or len(report['primary_episode_ids']) != COHORT_SIZE or len(report['episodes']) != COHORT_SIZE
            or report.get('excluded_episodes') != []
            or any(row.get('effective_model') != [MODEL] or row.get('effective_effort') != [EFFORT]
                   for row in report['episodes'])):
        raise ValueError('The phase analysis must cover the ten registered development episodes')

    packet, images = build_cohort(manifest, bottleneck_report, archive_root, cohort_size=COHORT_SIZE,
                                  require_mixed=False, max_packet_bytes=800_000, max_image_bytes=8_000_000)
    analysis = report['analysis']
    packet['development_phase_metrics'] = {
        'meaning': 'Offline aggregate diagnostic counts from the ten supplied traces',
        'analysis_sha256': digest(report_raw),
        'source_manifest_sha256': source_sha,
        'classified_episodes': analysis['classified_episodes'],
        'stages': {name: {**{metric: values[metric] for metric in METRICS},
                          **{metric: values.get(metric) for metric in EXECUTION_COST},
                          'tool_wall_coverage': {metric: count for metric, count in values.get('coverage', {}).items()
                                                 if metric in ('tool_wall_s_episodes', 'repeat_tool_wall_s_episodes')}}
                   for name, values in sorted(analysis['stage_metrics'].items())},
    }
    return packet, images


def _validation_plan(candidate):
    plan = dict(candidate['validation'])
    raw = plan.pop('proposed_arguments_json')
    schema = _schema(candidate['parameters'], allow_empty=True)['properties']
    from_frame = plan['parameters_from_developer_frame']
    proposed = None
    try:
        proposed = None if raw is None else json.loads(raw)
        if proposed is not None and (not isinstance(proposed, dict) or not proposed.keys() <= schema.keys()):
            raise ValueError('Proposed arguments must use declared parameter names')
        if len(set(from_frame)) != len(from_frame) or set(from_frame) - schema.keys():
            raise ValueError('Frame-derived arguments must use distinct declared parameter names')
        if proposed is not None:
            if proposed.keys() & set(from_frame):
                raise ValueError('A proposed value cannot also require a fresh observation')
            for name, value in proposed.items():
                _check_arg(value, schema[name], f'proposed_arguments.{name}')
    except (TypeError, ValueError) as error:
        plan['arguments_error'] = str(error)
        proposed = None
    return {**plan, 'proposed_arguments': proposed}


def register_proposals(proposal, packet, cost, output, library):
    """Retain each proposed candidate's disposition and publish supported bundles by hash."""
    candidates = proposal.get('candidates')
    if not isinstance(candidates, list):
        raise ValueError('The model response lacks a structured candidate list')
    results = []
    for position, candidate in enumerate(candidates, start=1):
        package = output / 'candidates' / f'{position:03d}'
        skill_id = candidate.get('skill_id') if isinstance(candidate, dict) else None
        result = {'position': position, 'skill_id': skill_id, 'candidate_sha256': None}
        try:
            if not isinstance(candidate, dict):
                raise ValueError('Expected a candidate object')
            validation = _validation_plan(candidate)
            write_candidate(candidate, packet, package, cost, allow_parameterless=True,
                            require_mixed_citations=False, validation_plan=validation)
            skill = library.add_candidate(package)
            result.update(status='candidate', candidate_sha256=skill.sha256,
                          package=str(package.relative_to(output)), validation=validation)
        except (AttributeError, KeyError, TypeError, ValueError, SyntaxError) as error:
            result.update(status='rejected_structural_checks', reason=str(error)[:600])
        results.append(result)
    (output / 'candidate_status.json').write_text(json.dumps(results, indent=2, ensure_ascii=False) + '\n',
                                                encoding='utf-8')
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--bottleneck-report', required=True, type=Path)
    parser.add_argument('--archive-root', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--codex', required=True, type=Path)
    parser.add_argument('--profile', required=True, type=Path)
    parser.add_argument('--library', type=Path, help='Candidate repository. Defaults to the extraction output directory.')
    parser.add_argument('--timeout-s', type=int, default=900)
    args = parser.parse_args()
    if args.timeout_s <= 0:
        parser.error('--timeout-s must be positive')
    output = args.out.resolve()
    packet, images = prepare_packet(args.manifest, args.bottleneck_report, args.archive_root)
    library = Library(args.library or output/'candidate_library')
    proposal, cost = extract_with_codex(packet, images, output, args.codex.resolve(), args.profile.resolve(),
                                       MODEL, EFFORT, args.timeout_s, instructions_override=INSTRUCTIONS,
                                       response_schema=RESPONSE_SCHEMA)
    results = register_proposals(proposal, packet, cost, output, library)
    summary = {'proposed': len(results), 'registered': sum(row['status'] == 'candidate' for row in results),
               'development_episodes': len(packet['episodes']), 'source_manifest': str(args.manifest.resolve()),
               'bottleneck_report': str(args.bottleneck_report.resolve()), 'candidate_library': str(library.root)}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()

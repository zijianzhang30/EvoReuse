"""Report native outcomes, model usage and skill usage without imputing missing values."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path


COMPOSITION_ARMS = ('A', 'B', 'C')
MATCH_FIELDS = (
    'scene_sha256', 'runtime_sha256', 'snapshot_sha256', 'v0_manifest_sha256', 'seed', 'layout_id',
    'motion_decision_budget', 'process_wall_budget_s', 'native_wall_budget_s', 'expected_model', 'expected_effort',
)
REPORT_METRICS = (
    'gpt_request_attempts', 'gpt_successful_responses', 'codex_otel_observed_attempts',
    'input_tokens', 'cached_input_tokens', 'output_tokens', 'reasoning_output_tokens',
    'model_request_wall_s', 'model_request_wall_s_observed', 'server_inference_time_s',
    'session_wall_s', 'first_frame_to_result_s', 'first_frame_to_first_success_s', 'first_frame_to_end_s', 'simulation_time_s',
    'simulation_time_from_first_frame_s',
    'tool_elapsed_s', 'retrieval_wall_s', 'skill_run_wall_s',
    'model_python_cells', 'model_python_bytes', 'model_python_lines', 'skill_wrapper_cells',
    'native_decisions', 'direct_decisions_exploration_proxy', 'executed_actions',
    'rejected_actions', 'action_timeouts', 'completed_steps', 'skill_decisions', 'skill_requests', 'skill_verified',
)
ACQUISITION_METRICS = ('concurrent_grasp_success', 'native_success', 'repeated_native_decisions',
                       'standard_token_value_usd', *REPORT_METRICS)
ACQUISITION_CUMULATIVE_FIELDS = ('gpt_request_attempts', 'codex_otel_observed_attempts', 'input_tokens',
                                 'output_tokens', 'cached_input_tokens', 'model_request_wall_s',
                                 'standard_token_value_usd', 'session_wall_s')


def _read(directory,name):
    path = directory/name
    return json.loads(path.read_text()) if path.is_file() else {}


def extraction_cost(telemetry):
    """Value observed Sol tokens using the published Standard Codex rate card."""
    total_in = telemetry.get('input_tokens')
    cached = telemetry.get('cached_input_tokens')
    total_out = telemetry.get('output_tokens')
    value = None
    if (telemetry.get('effective_models') == ['gpt-6.2-sol'] and telemetry.get('usage_complete') is True
            and all(type(n) is int and n >= 0 for n in (total_in, cached, total_out)) and cached <= total_in):
        value = round(((total_in - cached) * 2 + cached * .10 + total_out * 10) / 1_000_000, 6)
    return {**telemetry, 'standard_token_value_usd':value, 'actual_billed_usd':None}


def _cell_counts(directory, *, mcp_cell_indices=None):
    workspace = directory/'workspace'
    if not workspace.is_dir():
        return dict.fromkeys(('model_python_cells','model_python_bytes','model_python_lines','skill_wrapper_cells'))
    cells = [(path.name, path.read_bytes()) for path in workspace.glob('cell_*.py')]
    if mcp_cell_indices is None:
        model_cells = [code for _, code in cells if not code.startswith(b'def evoreuse_skill(robo):\n')]
    else:
        wrappers = {f'cell_{index:03d}.py' for index in mcp_cell_indices}
        model_cells = [
            code for name, code in cells
            if name not in wrappers or not code.startswith(b'# EvoReuse external Skill invocation\n')
        ]
    return {'model_python_cells':len(model_cells),'model_python_bytes':sum(map(len,model_cells)),
            'model_python_lines':sum(len(code.splitlines()) for code in model_cells),
            'skill_wrapper_cells':len(cells)-len(model_cells)}


def _elapsed_by_tool(tools):
    if tools is None:
        return None
    by_tool = {}
    for call in tools:
        by_tool.setdefault(call['name'], []).append(call.get('elapsed_s'))
    return {
        name: {
            'calls': len(samples),
            'latency_coverage': sum(sample is not None for sample in samples),
            'elapsed_s': samples,
        }
        for name, samples in by_tool.items()
    }


def _skill_channels(calls):
    by_channel = {}
    for call in calls:
        channel = call.get('channel') or 'unlabeled'
        bucket = by_channel.setdefault(channel, {'invocations':0, 'verified':0, 'decisions':0, 'cell_indices':set()})
        bucket['invocations'] += 1
        bucket['verified'] += call.get('status') == 'verified'
        bucket['decisions'] += call.get('decision_delta', 0)
        index = call.get('cell_index')
        if type(index) is int and index > 0:
            bucket['cell_indices'].add(index)
    for bucket in by_channel.values():
        bucket['cell_indices'] = sorted(bucket['cell_indices'])
    return by_channel


def _skill_path(study, events, calls):
    if study.get('skill_policy') == 'baseline' or study.get('arm') == 'A':
        return 'baseline'
    if any(event.get('status')=='verified' for event in calls):
        return 'skill_verified'
    if any(event.get('decision_delta',0)>0 for event in calls):
        return 'skill_motion_without_verification'
    if calls:
        return 'skill_called_without_motion'
    if any(e['event']=='inspect_skill' and e.get('status')=='ok' for e in events):
        return 'inspected_without_call'
    if any(e['event']=='search_skills' and e.get('returned_ids') for e in events):
        return 'retrieved_without_inspection'
    if any(e['event']=='search_skills' for e in events):
        return 'search_without_result'
    return 'recommendation_not_inspected' if study.get('skill_policy')=='recommend' else 'skill_tools_unused'


def _marker_grasp_stage(directory):
    path = directory/'episode.jsonl'
    if not path.is_file():
        return None
    holds = []
    with path.open() as actions:
        for line in actions:
            row = json.loads(line)
            if row.get('event') != 'transition':
                continue
            metrics = row.get('evaluation',{}).get('metrics',{})
            objects = metrics.get('objects',{})
            # Offline use of the native marker scorer's dual-finger contact proxy.
            body, cap = objects.get('body',{}), objects.get('cap',{})
            a = body.get('fingers',{}).get('left',[])
            b = cap.get('fingers',{}).get('right',[])
            if len(a)!=2 or len(b)!=2 or min(*a,*b)<=.05:
                continue
            criteria = metrics.get('criteria',{})
            pose = body.get('pose',[])
            tilt = None
            if len(pose)==7:
                w,x,y,z = pose[3:]
                norm = w*w+x*x+y*y+z*z
                if norm>0:
                    up = abs(1-2*(x*x+y*y)/norm)
                    tilt = round(math.degrees(math.asin(min(1,up))),3)
            holds.append({'step':row['step'],'body_axis_tilt_deg':tilt,
                          'axial_gap_mm':1000*criteria['current_axial_gap_m'] if 'current_axial_gap_m' in criteria else None,
                          'separated_while_held':criteria.get('separated_while_held')})
    before_separation = [h for h in holds if h['separated_while_held'] is False]
    return {'dual_contact_steps':len(holds),'pre_separation_dual_contact_steps':len(before_separation),
            'first_pre_separation_dual_contact':before_separation[0] if before_separation else None}


def _acquisition_metrics(directory, native, observed, valid):
    from EvoReuse.analysis.marker_stages import classify

    result = {'concurrent_grasp_success': None, 'repeated_native_decisions': None,
              'repeated_native_decisions_by_stage': None, 'first_failed_stage': None,
              'acquisition_stage_evidence_complete': False, 'acquisition_stage_evidence_issues': [],
              'standard_token_value_usd': None, 'actual_billed_usd': None}
    episode_path = directory/'episode.jsonl'
    if episode_path.is_file() and valid:
        with episode_path.open() as trace:
            classified = classify((json.loads(line) for line in trace), native)
        result.update(acquisition_stage_evidence_complete=classified['stage_evidence_complete'],
                      acquisition_stage_evidence_issues=classified['evidence_issues'])
        if classified['stage_evidence_complete']:
            stages = classified['stages']
            repeated = {name: stage['repeat_decisions'] for name, stage in stages.items()}
            grasp = stages['establish_dual_grasp']
            result.update(concurrent_grasp_success=grasp['completed'],
                          first_concurrent_grasp_step=grasp['first_completed_step'],
                          repeated_native_decisions=sum(repeated.values()),
                          repeated_native_decisions_by_stage=repeated,
                          first_failed_stage=classified['first_failed_stage'])
    observed_cost = extraction_cost({**observed, 'effective_models': observed.get('models')})
    result['standard_token_value_usd'] = observed_cost['standard_token_value_usd']
    return result


def episode(directory):
    native = _read(directory,'result.json')
    metrics = _read(directory,'metrics.json')
    generation = _read(directory,'generation.json')
    observed = generation.get('model_telemetry',{})
    study = _read(directory,'evoreuse.json')
    log = directory/'skill_events.jsonl'
    events = [json.loads(line) for line in log.read_text().splitlines() if line] if log.is_file() else []
    calls = [e for e in events if e['event']=='run_skill']
    skill_channels = _skill_channels(calls)
    mcp_cells = skill_channels.get('mcp', {}).get('cell_indices', []) if study.get('scope')=='composition' else None
    by_skill = {}
    for call in calls:
        stats = by_skill.setdefault(call.get('skill_id') or 'unidentified',{'calls':0,'motion_calls':0,'verified':0})
        stats['calls'] += 1
        stats['motion_calls'] += call.get('decision_delta',0)>0
        stats['verified'] += call.get('status')=='verified'
    decisions = native.get('decisions')
    skill_decisions = sum(e.get('decision_delta',0) for e in calls)
    good = sum(e.get('status')=='verified' for e in calls)
    valid = (native.get('evaluation_validity')=='valid' and type(native.get('success')) is bool
             and type(native.get('executed_actions')) is int and native['executed_actions']>0)
    settings_match = None
    if 'expected_model' in study:
        settings_match = (observed.get('models')==[study['expected_model']]
                          and observed.get('reasoning_efforts')==[study['expected_effort']])
        valid = valid and settings_match
    task_progress = (native.get('assessment') or {}).get('metrics', {}).get('criteria')
    acquisition = study.get('scope') == 'acquisition'
    return {'episode_id':directory.name, **study, 'valid':valid,
            'offline_marker_grasp_stage':_marker_grasp_stage(directory)
            if study.get('skill_policy') or study.get('scope') == 'composition' else None,
            **(_acquisition_metrics(directory, native, observed, valid) if acquisition else {}),
            'effective_model_and_effort_match': settings_match,
            'native_success':native.get('success') if valid else None,
            'native_status':native.get('status'),'native_evaluation_validity':native.get('evaluation_validity'),
            'native_task_progress':task_progress,
            'codex_thread_ids':generation.get('thread_ids'),
            'termination_reason':native.get('termination_reason'),
            **{k:observed.get(k) for k in ('gpt_request_attempts','gpt_successful_responses','input_tokens',
                'output_tokens','cached_input_tokens','reasoning_output_tokens','model_request_wall_s',
                'server_inference_time_s','server_inference_coverage','usage_coverage','gpt_attempt_coverage','usage_complete',
                'codex_otel_observed_attempts','model_request_wall_s_observed','model_request_latency_coverage')},
            **{k:metrics.get(k) for k in ('session_wall_s','first_frame_to_result_s','first_frame_to_first_success_s',
                                       'first_frame_to_end_s','simulation_time_s',
                                       'simulation_time_from_first_frame_s','tool_elapsed_s')},
            **{k:native.get(k) for k in ('executed_actions','rejected_actions','action_timeouts','completed_steps')},
            **_cell_counts(directory,mcp_cell_indices=mcp_cells),
            'tool_timings':_elapsed_by_tool(metrics.get('tools')),
            'native_decisions':decisions, 'direct_decisions_exploration_proxy':decisions-skill_decisions if decisions is not None else None,
            'skill_decisions':skill_decisions,'skill_requests':len(calls),'skill_verified':good,
            'skill_invocations_by_channel':skill_channels,
            'retrieval_wall_s':sum(e.get('elapsed_s',0) for e in events if e['event'] in ('search_skills','inspect_skill')),
            'skill_run_wall_s':sum(e.get('elapsed_s',0) for e in calls),
            'skill_path':_skill_path(study,events,calls),
            'skill_usage_by_id':by_skill,
            'reported_skill_decisions':[e['reason'] for e in events if e['event']=='skill_decision' and e.get('reason')],
            'skill_refusal_reasons':[e['reason'] for e in calls if e.get('reason')],
            'skill_status_counts':dict(Counter(e.get('status') for e in calls)),
            'skill_searches':sum(e['event']=='search_skills' for e in events),
            'nonempty_skill_searches':sum(e['event']=='search_skills' and bool(e.get('returned_ids')) for e in events),
            'skill_inspections':sum(e['event']=='inspect_skill' for e in events)}


def aggregate(rows):
    totals = {}
    for arm in sorted({row.get('arm') or 'unspecified' for row in rows}):
        eligible = [r for r in rows if (r.get('arm') or 'unspecified')==arm]
        valid = [r for r in eligible if r['valid']]
        successes = sum(r['native_success'] for r in valid)
        usage = {}
        for field in REPORT_METRICS:
            values = [r[field] for r in valid if r.get(field) is not None]
            usage[field] = {'observed_total':sum(values) if values else None,'coverage':len(values)}
        attempts = sum(r['skill_requests'] for r in valid)
        invoked = sum(r['skill_requests']>0 for r in valid)
        with_decisions = sum(r['skill_decisions']>0 for r in valid)
        verified = sum(r['skill_verified']>0 for r in valid)
        totals[arm] = {'launched':len(eligible),'valid':len(valid),'succeeded':successes,
                       'invalid':len(eligible)-len(valid),
                       'native_status_counts':dict(Counter(r.get('native_status') or 'missing' for r in eligible)),
                       'success_rate':successes/len(valid) if valid else None,
                       'usage':usage,'skill_requests':attempts,
                       'skill_invoked_episodes':invoked,'skill_motion_episodes':with_decisions,
                       'skill_verified_episodes':verified,
                       'skill_invocation_episode_rate':invoked/len(valid) if valid else None,
                       'skill_call_success_rate':sum(r['skill_verified'] for r in valid)/attempts if attempts else None,
                       'skill_motion_episode_rate':with_decisions/len(valid) if valid else None,
                       'skill_episode_reuse_rate':verified/len(valid) if valid else None}
    return totals


def diagnostic_blocks(rows):
    cases = {}
    for row in rows:
        if row.get('paired_arms')==list(COMPOSITION_ARMS) and row.get('scope') not in {'composition', 'acquisition'}:
            cases.setdefault((row['study_sha256'],row['case_id']),[]).append(row)
    blocks = []
    for (study,case),episodes in sorted(cases.items()):
        sessions = [row['codex_thread_ids'][0] for row in episodes if row.get('codex_thread_ids') and len(row['codex_thread_ids'])==1]
        complete = (len(episodes)==3 and {row['arm'] for row in episodes}=={'A','B','C'}
                    and all(row['valid'] for row in episodes) and len(set(sessions))==3
                    and all(episodes[0].get(k) is not None and len({row.get(k) for row in episodes})==1 for k in MATCH_FIELDS))
        blocks.append({'study_sha256':study,'case_id':case,'matched_valid_A_B_C':complete,
                       'valid_rounds_by_arm':dict(Counter(row['arm'] for row in episodes if row['valid']))})
    return blocks


def composition_blocks(rows):
    channels = {'A': None, 'B': 'mcp', 'C': 'inline'}
    settings = (*MATCH_FIELDS, 'composition_skill_id', 'composition_skill_sha256', 'composition_phase')
    cases = {}
    for row in rows:
        if row.get('scope') == 'composition':
            cases.setdefault((row['study_sha256'],row['case_id']), []).append(row)
    blocks = []
    for (study,case),episodes in sorted(cases.items()):
        by_arm = {row['arm']:row for row in episodes}
        first = episodes[0]
        phase = first.get('composition_phase')
        sessions = [ids[0] for row in episodes
                    if isinstance(ids := row.get('codex_thread_ids'), list) and len(ids)==1 and ids[0]]
        matched = (
            len(episodes)==3 and set(by_arm)==set(COMPOSITION_ARMS) and len(set(sessions))==3
            and phase in ('development','heldout')
            and all(row['valid'] and row.get('paired_arms')==list(COMPOSITION_ARMS) for row in episodes)
            and all(first.get(key) is not None and all(row.get(key)==first[key] for row in episodes) for key in settings)
            and all(by_arm[arm].get('skill_composition_mode')==(channel or 'baseline')
                    for arm,channel in channels.items())
            and by_arm['A'].get('harness_arm')=='A'
            and all(by_arm[arm].get('harness_arm')=='D' for arm in ('B','C'))
            and all(set(by_arm[arm].get('skill_invocations_by_channel',{})) <= ({channel} if channel else set())
                    for arm,channel in channels.items())
        )
        comparisons = {}
        if matched:
            for arm,baseline in (('B','A'),('C','A'),('C','B')):
                current, reference = by_arm[arm],by_arm[baseline]
                comparisons[f'{arm}_minus_{baseline}'] = {
                    key: current[key]-reference[key] if current.get(key) is not None and reference.get(key) is not None else None
                    for key in REPORT_METRICS
                }
        blocks.append({'study_sha256':study,'case_id':case,'composition_phase':phase,
                       'composition_skill_id':first.get('composition_skill_id'),
                       'composition_skill_sha256':first.get('composition_skill_sha256'),'matched_valid_A_B_C':matched,
                       'valid_rounds_by_arm':dict(Counter(row['arm'] for row in episodes if row['valid'])),
                       **comparisons})
    return blocks


def acquisition_blocks(rows):
    settings = [field for field in MATCH_FIELDS if field != 'snapshot_sha256']
    settings.extend(('acquisition_protocol_sha256', 'source_packet_sha256', 'snapshot_sha256_by_arm'))
    cases = {}
    for row in rows:
        if row.get('scope') == 'acquisition':
            cases.setdefault((row['study_sha256'], row['case_id']), []).append(row)
    blocks = []
    for (study, case), episodes in sorted(cases.items()):
        valid = [row for row in episodes if row['valid']]
        valid_counts = Counter(row['arm'] for row in valid)
        by_arm = {row['arm']: row for row in valid}
        first = valid[0] if valid else {}
        sessions = [ids[0] for row in valid
                    if isinstance(ids := row.get('codex_thread_ids'), list) and len(ids) == 1 and ids[0]]
        expected = first.get('snapshot_sha256_by_arm')
        matched = (
            valid_counts == dict.fromkeys(COMPOSITION_ARMS, 1) and len(set(sessions)) == len(COMPOSITION_ARMS)
            and all(row.get('paired_arms') == list(COMPOSITION_ARMS) for row in valid)
            and all(first.get(key) is not None and all(row.get(key) == first[key] for row in valid) for key in settings)
            and isinstance(expected, dict) and set(expected) == set(COMPOSITION_ARMS) and expected['A'] is None
            and all(by_arm[arm].get('snapshot_sha256') == expected[arm] for arm in COMPOSITION_ARMS)
            and by_arm['A'].get('harness_arm') == 'A'
            and all(by_arm[arm].get('harness_arm') == 'D' for arm in ('B', 'C'))
            and by_arm['B'].get('skill_prompt_sha256') is not None
            and by_arm['B']['skill_prompt_sha256'] == by_arm['C'].get('skill_prompt_sha256')
        )
        comparisons = {}
        if matched:
            for arm, baseline in (('B', 'A'), ('C', 'A'), ('C', 'B')):
                current, reference = by_arm[arm], by_arm[baseline]
                comparisons[f'{arm}_minus_{baseline}'] = {
                    key: current[key] - reference[key] if current.get(key) is not None and reference.get(key) is not None else None
                    for key in ACQUISITION_METRICS
                }
        excluded = [{key: row.get(key) for key in ('episode_id', 'arm', 'native_status', 'native_evaluation_validity',
                                                   'termination_reason', 'effective_model_and_effort_match')}
                    for row in episodes if not row['valid']]
        blocks.append({'study_sha256': study, 'case_id': case, 'matched_valid_A_B_C': matched,
                       'valid_rounds_by_arm': dict(valid_counts),
                       'duplicate_valid_arms': sorted(arm for arm, count in valid_counts.items() if count > 1),
                       'excluded_attempts': excluded,
                       'selected_episode_ids_by_arm': {arm: row.get('episode_id') for arm, row in by_arm.items()} if matched else {},
                       **comparisons})
    return blocks


def acquisition_aggregate(rows):
    rows = [row for row in rows if row.get('scope') == 'acquisition']
    output = {}
    matched = {(row['study_sha256'], row['case_id']) for row in acquisition_blocks(rows) if row['matched_valid_A_B_C']}
    for arm in COMPOSITION_ARMS:
        launched = [row for row in rows if row['arm'] == arm]
        selected = [row for row in launched if row['valid'] and (row['study_sha256'], row['case_id']) in matched]
        grasp = [row['concurrent_grasp_success'] for row in selected if row.get('concurrent_grasp_success') is not None]
        by_stage = Counter()
        stages_seen = 0
        for row in selected:
            if row.get('repeated_native_decisions_by_stage') is not None:
                by_stage.update(row['repeated_native_decisions_by_stage'])
                stages_seen += 1
        usage = {}
        for field in ACQUISITION_METRICS[2:]:
            observed = [row[field] for row in selected if row.get(field) is not None]
            usage[field] = {'observed_total': sum(observed) if observed else None, 'coverage': len(observed)}
        cumulative = {}
        for field in ACQUISITION_CUMULATIVE_FIELDS:
            observed = [row[field] for row in launched if row.get(field) is not None]
            cumulative[field] = {'observed_total': sum(observed) if observed else None, 'coverage': len(observed),
                                 'complete_total': sum(observed) if observed and len(observed) == len(launched) else None}
        output[arm] = {'matched_rounds': len(selected), 'native_successes': sum(row['native_success'] for row in selected),
                       'native_success_rate': sum(row['native_success'] for row in selected)/len(selected) if selected else None,
                       'concurrent_grasp_successes': sum(grasp), 'concurrent_grasp_coverage': len(grasp),
                       'concurrent_grasp_success_rate': sum(grasp)/len(grasp) if grasp else None,
                       'repeated_native_decisions_by_stage': dict(by_stage) if stages_seen else None,
                       'repeated_native_decisions_stage_coverage': stages_seen, 'usage': usage,
                       'launched': len(launched), 'cumulative_online_usage': cumulative, 'actual_billed_usd': None}
    return output


def paired_case_status(rows):
    roles = {}
    for row in rows:
        if 'study_sha256' not in row or row.get('scope') in {'composition', 'acquisition'}:
            continue
        key = (row['study_sha256'],row['case_id'])
        case = roles.setdefault(key,{})
        case.setdefault(row['arm'],[]).append(row)
    results = []
    for (study,case),arms in sorted(roles.items()):
        counts = {arm:sum(row['valid'] for row in values) for arm,values in arms.items()}
        pair = [arms[arm][0] for arm in ('A','D') if len(arms.get(arm,[]))==1]
        matched = False
        deltas = {}
        if len(pair)==2 and all(row['valid'] for row in pair):
            baseline, skill = pair
            sessions = [row.get('codex_thread_ids') for row in pair]
            matched = (all(baseline.get(k) is not None and baseline.get(k)==skill.get(k) for k in MATCH_FIELDS)
                       and all(isinstance(ids,list) and len(ids)==1 for ids in sessions)
                       and sessions[0]!=sessions[1])
            if matched:
                measured = ('gpt_request_attempts','input_tokens','output_tokens','reasoning_output_tokens',
                            'model_request_wall_s','first_frame_to_result_s','model_python_cells','model_python_bytes',
                            'direct_decisions_exploration_proxy')
                deltas = {k:skill[k]-baseline[k] if skill[k] is not None and baseline[k] is not None else None
                          for k in measured}
        results.append({'study_sha256':study,'case_id':case,'matched_valid_A_D':matched,
                        'matched_valid_quartet':all(len(arms.get(arm,[]))==counts.get(arm)==1
                                                    for arm in ('A','B','C','D')),
                        'valid_rounds_by_arm':counts,'D_minus_A':deltas})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episodes',nargs='+',type=Path)
    parser.add_argument('--extraction-cost',type=Path,action='append',default=[])
    parser.add_argument('--verification-report',type=Path,action='append',default=[])
    args=parser.parse_args()
    rows=[episode(path) for path in args.episodes]
    print(json.dumps({'episodes':rows,'by_arm':aggregate(rows),'pairing':paired_case_status(rows),
                      'diagnostic_blocks':diagnostic_blocks(rows),
                      'composition_blocks':composition_blocks(rows),
                      'acquisition_blocks':acquisition_blocks(rows),
                      'acquisition_by_arm':acquisition_aggregate(rows) if any(row.get('scope') == 'acquisition' for row in rows) else {},
                      'composition_by_phase':{
                          phase:aggregate([row for row in rows if row.get('scope')=='composition'
                                           and row.get('composition_phase')==phase])
                          for phase in ('development','heldout')
                      },
                      'development_extraction_cost':[extraction_cost(json.loads(p.read_text())) for p in args.extraction_cost],
                      'development_verification_cost':[{'developer_cases':v.get('developer_cases'),
                           'per_case_wall_s':[row.get('wall_s') for row in v.get('outcomes',[])]}
                           for v in (json.loads(p.read_text()) for p in args.verification_report)]},
                     indent=2,ensure_ascii=False))


if __name__ == '__main__':
    main()

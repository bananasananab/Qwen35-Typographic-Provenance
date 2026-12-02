"""Choose a batch size using only fixed-order diagnostic metadata and logits."""
import argparse, json, math, struct, datetime, uuid
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from batch_compare import checked_run, compare
from score_helpers import fixed_ids, sha, check_formal_config

ORDER = ((16, 1), (32, 1), (64, 1), (64, 2), (32, 2), (16, 2))

def quantize(seconds):
    return Decimal(str(seconds)).quantize(Decimal('0.001'), rounding=ROUND_HALF_UP)

def decide(entries, ids, registration=None):
    if len(ids) != 1000 or len(set(ids)) != 1000: raise ValueError('Expected 1000 unique IDs')
    if registration is not None: check_formal_config(20261111,16,{'batch_star':16},registration)
    if [(x['batch_size'], x['repeat']) for x in entries] != list(ORDER): raise ValueError('Wrong run order')
    accepted, eliminated, results = {}, {}, {}
    config = None
    previous_end = None; seen_runs = set(); evidence = []
    for entry in entries:
        batch, repeat = entry['batch_size'], entry['repeat']
        meta = json.loads((Path(entry['path']) / 'metadata.json').read_text(encoding='utf8'))
        if meta['batch_size'] != batch: raise ValueError('Batch mismatch')
        try:
            run_id = str(uuid.UUID(meta['run_uuid']))
            start = datetime.datetime.fromisoformat(meta['started_utc'])
            end = datetime.datetime.fromisoformat(meta['finished_utc'])
            if start.tzinfo is None or end.tzinfo is None or end < start or (previous_end is not None and start < previous_end) or run_id in seen_runs: raise ValueError('Invalid process ordering')
        except (KeyError, TypeError, AttributeError) as exc: raise ValueError('Missing process evidence') from exc
        seen_runs.add(run_id); previous_end=end
        evidence.append({'batch_size':batch,'repeat':repeat,'metadata_sha256':sha(Path(entry['path'])/'metadata.json'),'status':meta.get('exit_status')})
        status = meta['exit_status']
        if status not in ('ok', 'oom'): raise ValueError('Execution failure')
        if status == 'oom':
            if batch == 16: raise ValueError('b16 OOM')
            eliminated[batch] = 'oom'; continue
        total, peak = meta['total_memory_bytes'], meta['peak_reserved_bytes']
        if not isinstance(total, int) or not isinstance(peak, int) or total <= 0 or peak < 0: raise ValueError('Invalid memory')
        rows, meta = checked_run(entry['path'], ids, batch)
        evidence[-1]['scores_sha256'] = meta['scores_sha256']
        configuration = tuple(meta.get(k) for k in ('weights_sha256','no_adapter','manifest_sha256','stable_fingerprint_sha256','package_sha256'))
        if registration is not None:
            if meta.get('stable_fingerprint_sha256') != registration.get('stable_fingerprint_sha256') or meta.get('package_sha256') != registration.get('package_sha256'): raise ValueError('Unregistered environment')
            old = registration.get('old_c_weights', {})
            if old.get('sha256') != '0cb7f1dc2dede4f50497bf92c13204ce1504db514d0c746ae19ad2c936f7c1e9': raise ValueError('Old C hash not registered')
            if meta.get('seed') != 20261111: raise ValueError('Wrong diagnostic seed')
            if meta.get('no_adapter') is True:
                if not old.get('path') or Path(old['path']).exists() or meta.get('weights_sha256') is not None: raise ValueError('Invalid no-adapter fallback')
            elif meta.get('no_adapter') is not False or meta.get('weights_sha256') != old['sha256']: raise ValueError('Wrong diagnostic adapter')
        if config is None: config = configuration
        elif config != configuration: raise ValueError('Diagnostic model or manifest mismatch')
        seconds = meta['seconds']
        if not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0 or meta['rows'] != 1000: raise ValueError('Invalid timing')
        if peak * 10 > total * 9:
            if batch == 16: raise ValueError('b16 memory limit')
            eliminated[batch] = 'memory'
        key = batch, repeat
        accepted[key] = (rows, seconds)
    for batch in (16, 32, 64):
        if (batch, 1) in accepted and (batch, 2) in accepted:
            paths = [entry['path'] for entry in entries if entry['batch_size']==batch]
            comparison = compare(paths[0],paths[1],ids,batch,batch)
            if not comparison['logits_bitwise_equal']: raise ValueError('Repeat logits differ')
        if batch not in eliminated:
            if (batch, 1) not in accepted or (batch, 2) not in accepted: raise ValueError('Missing repeat')
            seconds = accepted[batch, 1][1] + accepted[batch, 2][1]
            results[batch] = {'seconds': seconds, 'quantized_seconds': str(quantize(seconds)), 'rows': 2000, 'throughput': 2000 / seconds}
    winner = min(results, key=lambda b: (Decimal(results[b]['quantized_seconds']), b))
    return {'batch_star': winner, 'candidates': results, 'eliminated': eliminated, 'quantization': 'total seconds, decimal 0.001, ROUND_HALF_UP', 'run_evidence': evidence}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', required=True, type=Path, help='JSON list of six {batch_size,repeat,path} entries')
    p.add_argument('--ids', required=True, type=Path); p.add_argument('--registration',required=True,type=Path); p.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    ids = json.loads(a.ids.read_text(encoding='utf-8-sig'))
    if ids != fixed_ids(): raise ValueError('IDs must equal frozen val order')
    result = decide(json.loads(a.runs.read_text(encoding='utf-8-sig')), ids, json.loads(a.registration.read_text(encoding='utf-8-sig')))
    result['registration_sha256'] = sha(a.registration)
    result['runs_sha256'] = sha(a.runs)
    result['ids_sha256'] = sha(a.ids)
    with a.out.open('x', encoding='utf8') as f: json.dump(result, f, indent=2)
if __name__ == '__main__': main()

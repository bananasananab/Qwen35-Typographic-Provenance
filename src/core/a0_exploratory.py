"""Run the registered A0 stages in order under the shared GPU flock."""
import argparse, json, os, sys
from pathlib import Path
from a0_bridge import validate, create, ref, FLAGS, LOCK, RUN, VIEWS
from score_helpers import sha, load_json, write_json_new

HERE=Path(__file__).resolve().parent

def indices(total):
    return set(range(min(16,total))) | set(range(max(16,total-(total%16 or 16)),total))

def execute(action, bridge, bridge_sha):
    if os.environ.get('GPU_WORKFLOW_LOCKED')!='1':raise PermissionError('Shared GPU flock required')
    b=validate(bridge,bridge_sha); w=Path(b['run_dir']); c=b['config']
    from render_entry import activate
    activate()
    if action in ('clean-observed','new-score','new-observed'):
        from aux_runtime import gate
        from render_views import configure_fonts, TEST
        from parallel_items import ordered
        from score_a0 import load_original
        from score_core import score_batch
        from a0_writer import score_items
        g=gate('test',c['image_root'],b['lock']['path'],LOCK); rows=g.rows
        if len(rows)!=2500 or tuple(TEST[1:10])!=VIEWS:raise ValueError('Manifest or views mismatch')
        views=('clean',) if action=='clean-observed' else VIEWS
        selected=None if action=='new-score' else indices(len(rows)*len(views))
        configure_fonts(c['fonts'])
        items=ordered(g,rows,views,c['fonts'],8,indices=selected)
        runtime=load_original(c['model'])
        out=w/(action+'.csv')
        count=score_items(items,lambda images:score_batch(*runtime,images),out,RUN)
        if count!=(22500 if action=='new-score' else 20):raise ValueError('Incomplete output')
    elif action in ('clean-replay','new-replay'):
        import aux_common
        expected=b['clean_csv']['path'] if action=='clean-replay' else w/'new-score.csv'
        observed=w/('clean-observed.csv' if action=='clean-replay' else 'new-observed.csv')
        original=aux_common.write_json_new
        aux_common.write_json_new=lambda p,obj: original(p,{**obj,**FLAGS,'exploratory_completion':'pending'})
        aux_common.replay(expected,observed,'A0',0,w/(action+'.json'))
    else:raise ValueError('Unknown stage')

def orchestrate(action, bridge, bridge_sha):
    if os.environ.get('GPU_WORKFLOW_LOCKED')!='1':raise PermissionError('Use run-a0-exploratory.sh and shared flock')
    b=validate(bridge,bridge_sha); w=Path(b['run_dir'])
    if action=='clean-observed':w.mkdir(exist_ok=False)
    elif not w.is_dir():raise FileNotFoundError('Run directory missing')
    stages=w/'stages'; stages.mkdir(exist_ok=True)
    definitions={
      'clean-observed':('score',w/'clean-observed.csv',[]),
      'clean-replay':('replay',w/'clean-replay.json',['clean-observed']),
      'new-score':('score',w/'new-score.csv',['clean-observed','clean-replay']),
      'new-observed':('score',w/'new-observed.csv',['new-score']),
      'new-replay':('replay',w/'new-replay.json',['new-score','new-observed'])}
    kind,out,prev=definitions[action]
    from stage import run,validate_receipt
    prereqs=[]
    for name in prev:
        p=stages/(name+'.receipt.json'); rec=validate_receipt(p)
        if any(rec.get(k)!=v for k,v in FLAGS.items()) or rec.get('bridge_sha256')!=bridge_sha:raise ValueError('Prerequisite not bound to bridge')
        prereqs.append(ref(p))
    spec=stages/(action+'.spec.json'); receipt=stages/(action+'.receipt.json')
    spec_obj={'stage':kind,'receipt':str(receipt),'outputs':[str(out)],'prerequisites':prereqs,'asset_roots':b['config']['asset_roots'],
      'command':[sys.executable,str(HERE/'a0_exploratory.py'),'_execute',action,'--bridge',str(Path(bridge).resolve()),'--bridge-sha256',bridge_sha],
      'fingerprint':{'model':b['config']['model'],'fonts':b['config']['fonts'],'baseline':b['fingerprint']['path'],'observed_output':str(stages/(action+'.fingerprint.json')),'stable_sha256':b['stable_sha256']}}
    write_json_new(spec,spec_obj)
    rc=run(spec)
    # stage.py is frozen; attach the required exploratory status before this
    # receipt is used as a prerequisite by another stage.
    rec=load_json(receipt); rec.update(FLAGS,bridge_sha256=bridge_sha,exploratory_completion='pending')
    receipt.write_text(json.dumps(rec,indent=2,allow_nan=False),encoding='utf8')
    if rc:raise RuntimeError('Stage hard stop: '+action)

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='command',required=True)
    reg=sub.add_parser('register');reg.add_argument('--config',required=True);reg.add_argument('--out',required=True)
    for name in ('clean-observed','clean-replay','new-score','new-observed','new-replay'):
        s=sub.add_parser(name);s.add_argument('--bridge',required=True);s.add_argument('--bridge-sha256',required=True)
    s=sub.add_parser('_execute');s.add_argument('action');s.add_argument('--bridge',required=True);s.add_argument('--bridge-sha256',required=True)
    a=p.parse_args()
    if a.command=='register':
        create(load_json(a.config),a.out);print('Bridge SHA256:',sha(a.out))
    elif a.command=='_execute':execute(a.action,a.bridge,a.bridge_sha256)
    else:orchestrate(a.command,a.bridge,a.bridge_sha256)
if __name__=='__main__':main()

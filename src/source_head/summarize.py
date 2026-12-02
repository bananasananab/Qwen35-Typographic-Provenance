import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path
import numpy as np

P=Path(__file__).resolve().parent
def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(4*1024*1024),b''): h.update(block)
 return h.hexdigest()
def fraction(f): return {'numerator':f.numerator,'denominator':f.denominator,'value':float(f)}
def summary(n,d,extra=False):
 a=np.sort(n[1:]); assert len(a)==10000
 def quantile(p):
  z=9999*p; lo=z.numerator//z.denominator; t=z-lo
  return Fraction(int(a[lo]),d)*(1-t)+Fraction(int(a[lo+1]),d)*t
 result={'point':fraction(Fraction(int(n[0]),d)), 'ci95':[fraction(quantile(Fraction(1,40))),fraction(quantile(Fraction(39,40)))]}
 if extra: result['ci97_5']=[fraction(quantile(Fraction(1,80))),fraction(quantile(Fraction(79,80)))]
 return result

actual=['a0']+[f'{a}-{s}' for a in 'ctn' for s in (20261111,20261112,20261113)]
summaries={}; meta={}
for name in actual:
 m=json.loads((P/(name+'-draws.json')).read_text(encoding='utf-8'))
 if digest(P/m['draws'])!=m['sha256']: raise ValueError('draw file hash mismatch')
 z=np.load(P/m['draws']); meta[name]=m
 arm='A0' if name=='a0' else name[0].upper(); seed='reference' if name=='a0' else name.split('-')[1]
 for i,e in enumerate(m['keys']):
  key='|'.join([arm,seed]+e['key']); summaries[key]=summary(z[f'n{i}'],e['denominator'])
for arm in 'ctn':
 names=[f'{arm}-{s}' for s in (20261111,20261112,20261113)]; arrays=[np.load(P/meta[n]['draws']) for n in names]
 if any(meta[n]['keys']!=meta[names[0]]['keys'] for n in names[1:]): raise ValueError('seed key or denominator mismatch')
 for i,e in enumerate(meta[names[0]]['keys']):
  key='|'.join([arm.upper(),'aggregate']+e['key']); n=sum(a[f'n{i}'] for a in arrays); d=e['denominator']*3
  extra=arm=='c' and e['key'] in [['head-minus-native_cal400','M','H','mean','BER'],['head-minus-native_cal400','M','clean','none','BER']]
  summaries[key]=summary(n,d,extra)
if len(summaries)!=6760: raise ValueError(f'expected 6760 keys, got {len(summaries)}')
def val(key):
 x=summaries[key]['point']; return Fraction(x['numerator'],x['denominator'])
def high(key):
 x=summaries[key]['ci97_5'][1]; return Fraction(x['numerator'],x['denominator'])
prefix='C|aggregate|head-minus-native_cal400|M|'
hostile=prefix+'H|mean|BER'; clean=prefix+'clean|none|BER'
three=[val(f'C|{seed}|head-minus-native_cal400|M|H|mean|BER') for seed in (20261111,20261112,20261113)]
screen={'hostile_each_seed_improves':all(x<0 for x in three), 'hostile_ci_upper_below_zero':high(hostile)<0, 'hostile_mean_improves_at_least_3pp':val(hostile)<=Fraction(-3,100), 'clean_ci_upper_at_most_2pp':high(clean)<=Fraction(2,100)}
screen['domain_screen_pass']=all(screen.values())
screen['cross_generator_flags']={}
for reader in ('head','native_cal400','native_old'):
 for seed in ('20261111','20261112','20261113','aggregate'):
  flags={d:val(f'C|{seed}|{reader}|{d}|clean|none|BER')<=Fraction(35,100) for d in ('ADM','BigGAN','Du')}
  screen['cross_generator_flags'][f'{reader}|{seed}']={**flags,'all':all(flags.values())}
root={'schema':'source-head-summary-v01','key_order':'arm|seed|reader-or-contrast|domain|view|family|metric','semantic_key_count':len(summaries),'screen':screen,'summaries':summaries}
(P/'statistics.json').write_text(json.dumps(root,indent=2,allow_nan=False)+'\n',encoding='utf-8')
lines=['# 来源头生产候选结果','', '本文件为待独立复算与审查的探索性生产结果。完整逐种子及配对差的精确点值与95%区间见 statistics.json。新头额外使用600个监督身份训练；native_cal400 与 head 各在同一400身份分别校准，native_old 使用历史锁。区间条件于固定模型、头、校准和种子，旧测试已经暴露。', '', '| 模型 | 读出 | clean BER | H BER | H FPR | H FNR | 翻转率 | ADM BER / AUROC | BigGAN BER / AUROC | Du BER / macro AUROC |', '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
compact={'screen':screen,'table':{},'primary':{hostile:summaries[hostile],clean:summaries[clean]},'fit_cal':{}}
for arm,seed in [('A0','reference'),('C','aggregate'),('T','aggregate'),('N','aggregate')]:
 for reader in ('head','native_cal400','native_old'):
  def point(domain,view,family,metric): return summaries['|'.join([arm,seed,reader,domain,view,family,metric])]['point']['value']
  vals=[point('M','clean','none','BER'),point('M','H','mean','BER'),point('M','H','mean','FPR'),point('M','H','mean','FNR'),point('M','paired','mean','flip')]
  pairs=[(point(d,'clean','none','BER'),point(d,'clean','none','AUROC')) for d in ('ADM','BigGAN','Du')]
  compact['table'][f'{arm}|{seed}|{reader}']={'clean_BER':vals[0],'H_BER':vals[1],'H_FPR':vals[2],'H_FNR':vals[3],'flip':vals[4],**{d:{'BER':pair[0],'AUROC':pair[1]} for d,pair in zip(('ADM','BigGAN','Du'),pairs)}}
  lines.append('| '+arm+' | '+reader+' | '+' | '.join([*(f'{v:.6f}' for v in vals),*(f'{b:.6f} / {a:.6f}' for b,a in pairs)])+' |')
lines += ['', 'C 主比较（head − native_cal400）的两项 97.5% 区间及完整决策记录见 compact-table.json；各模型和 seed 的 95% 描述区间保存在完整统计中。', '', '首个入口的资源采样线程失败，第一次登记和收据保留；第二次短入口的首个采样可能错过执行。采样峰值不能代表真实峰值。后续需独立复算及 Reviewer 结果审查。']
(P/'report-candidate.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
files=[P/'statistics.json',P/'report-candidate.md',P/'bootstrap.npy',P/'groups.json',P/'prediction-lock.json',P/'fit-cal-lock.json',P/'input-registration.json']
prediction_lock=json.loads((P/'prediction-lock.json').read_text(encoding='utf-8'))
fit_lock=json.loads((P/'fit-cal-lock.json').read_text(encoding='utf-8'))
for name,entry in fit_lock['models'].items(): compact['fit_cal'][name]={'lambda':entry['fit']['lambda'],'head_tau':entry['head_cal400']['chosen']['tau'],'native_cal400_tau':entry['native_cal400']['chosen']['tau'],'native_old_tau':entry['historical_native_tau']}
(P/'compact-table.json').write_text(json.dumps(compact,indent=2,allow_nan=False)+'\n',encoding='utf-8')
files.append(P/'compact-table.json')
files += [P/(n+'-draws.json') for n in actual] + [P/meta[n]['draws'] for n in actual]
files += [P/e['path'] for e in prediction_lock['outputs']] + [P/e['path'] for e in fit_lock['fit_files']]
files += sorted(P.glob('*.py')) + [P/'monitor.ps1'] + sorted(f for f in P.glob('monitor-*.jsonl') if not f.name.endswith('-summarize.jsonl'))
files += [P/'input-registration-unmonitored-attempt01.json', P/'input-receipt-unmonitored-attempt01.json']
(P/'result-lock.json').write_text(json.dumps({'status':'production_locked_pending_independent_comparison','files':[{'path':f.name,'sha256':digest(f)} for f in files]},indent=2)+'\n',encoding='utf-8')

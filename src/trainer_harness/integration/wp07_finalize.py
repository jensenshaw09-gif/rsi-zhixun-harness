"""Post-run, hash-bound compatibility freeze; original numerical result is immutable."""
import hashlib,json,sys
from datetime import datetime,timezone
from pathlib import Path
from trainer_harness.policy import validate_bundle

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def finalize(root,review_path):
 root=Path(root).resolve(strict=True);review_path=Path(review_path).resolve(strict=True);review=json.loads(review_path.read_text(encoding='utf8'))
 if review.get('kind') != 'independent_post_proposal_semantic_compatibility_review' or type(review.get('compatibility')) is not bool:
  raise ValueError('valid independent compatibility review required')
 required=('proposal_trace','candidate_bundle','base_bundle','snapshot','comparison','preregistered_config','baseline_evidence','m1_summary')
 if not set(required).issubset(review.get('bindings',{})):raise ValueError('incomplete independent bindings')
 for key in required:
  ref=review['bindings'][key];p=Path(ref['path']).resolve(strict=True)
  if sha(p)!=ref['sha256']:raise ValueError('independent review evidence changed: '+key)
 if root/'proposal' not in Path(review['bindings']['proposal_trace']['path']).resolve().parents:raise ValueError('proposal trace belongs to another run')
 for k,n in [('candidate_bundle','candidate-bundle.json'),('base_bundle','base-bundle.json'),('snapshot','snapshot.json'),('comparison','comparison.json')]:
  if Path(review['bindings'][k]['path']).resolve() != root/n:raise ValueError('review bound to a different run')
 frozen=json.loads((root/'frozen-sources.json').read_text(encoding='utf8'))
 for name,expected in frozen['files'].items():
  if sha(root/'execution-sources'/name)!=expected:raise ValueError('original execution source differs: '+name)
 numerical_path=root/'promotion.json';numerical=json.loads(numerical_path.read_text(encoding='utf8'))
 base=validate_bundle(json.loads((root/'base-bundle.json').read_text(encoding='utf8')));candidate=validate_bundle(json.loads((root/'candidate-bundle.json').read_text(encoding='utf8')))
 compatible=review.get('compatibility') is True; numeric=numerical['decision']['decision']=='promote_development_candidate'; promoted=compatible and numeric
 active=candidate if promoted else base
 result={'schema_version':1,'kind':'post_run_independent_compatibility_freeze','created_utc':datetime.now(timezone.utc).isoformat(),
  'status':'promote_development_candidate' if promoted else 'reject_candidate','numerical_gate_decision':numerical['decision']['decision'],
  'independent_compatibility':compatible,'reason':'both gates pass' if promoted else ('independent_compatibility_failed' if not compatible else 'numerical_gate_failed'),
  'active_bundle_sha256':active['sha256'],'active_bundle':active,'candidate_bundle_sha256':candidate['sha256'],'production_validated':False,
  'inputs':{'numerical_promotion':{'path':str(numerical_path),'sha256':sha(numerical_path)},'independent_review':{'path':str(review_path),'sha256':sha(review_path)}},
  'original_execution_sources':{'path':str(root/'frozen-sources.json'),'sha256':sha(root/'frozen-sources.json'),'combined_sha256':frozen['combined_sha256']},
  'timing':'independent semantic review after proposal; no retroactive claim of pre-experiment gate'}
 path=root/'final-policy-freeze.json'
 if path.exists():
  previous=json.loads(path.read_text(encoding='utf8'))
  for key in ('status','numerical_gate_decision','independent_compatibility','reason','active_bundle_sha256','candidate_bundle_sha256','inputs','original_execution_sources'):
   if previous.get(key)!=result.get(key):raise ValueError('existing final freeze differs from verified inputs')
 else:
  with path.open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
 return {'status':result['status'],'active_bundle_sha256':active['sha256'],'path':str(path),'sha256':sha(path)}
def main():
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('--run-dir',required=True);parser.add_argument('--review',required=True);args=parser.parse_args()
 print(json.dumps(finalize(args.run_dir,args.review),ensure_ascii=False))
if __name__=='__main__':main()

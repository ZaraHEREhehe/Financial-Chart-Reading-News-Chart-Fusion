"""Presence/structure audit of the exact final ZIP; does not train or run models."""
from pathlib import Path
import zipfile,json,re,io,hashlib,sys
import numpy as np
if len(sys.argv)!=2:raise SystemExit('Usage: python verify_submission.py /path/to/i230681_iXXXXXX_Project.zip')
archive=Path(sys.argv[1]);findings=[]
def check(ok,item,detail=''):
 findings.append({'item':item,'pass':bool(ok),'detail':detail});print(('PASS' if ok else 'TODO')+' — '+item+(': '+detail if detail else ''))
check(re.fullmatch(r'i\d{6}_i\d{6}_Project\.zip',archive.name) is not None,'ZIP name follows iYYNNNN_iYYNNNN_Project.zip')
with zipfile.ZipFile(archive) as z:
 check(z.testzip() is None,'ZIP integrity')
 names=set(n for n in z.namelist() if not n.endswith('/'))
 for name in ['notebooks/part1_vision.ipynb','notebooks/part2_nlp_fusion.ipynb','report.pdf','README.txt','requirements.txt']:
  check(name in names,name)
 for name in ['detection_results.csv','trend_results.csv','sentiment_results.csv','market_results.csv','hyperparameter_log.csv','chart_embeddings.npy','embedding_index.csv']:
  check(any(n.startswith('results/') and Path(n).name==name for n in names),'results/'+name)
 for name in ['yolo_A/best.pt','yolo_B/best.pt','yolo_C/best.pt','yolo_Y1/Y1/best.pt','cnn_R4/R4/r4_best.pt']:
  check('checkpoints/part1/'+name in names,'Part1 checkpoint '+name)
 for base,weight in [
  ('part1_cnn_training_outputs.zip','cnn_best.pt'),
  ('part1_cnn_S1_scheduler_trial_outputs.zip','s1_best.pt'),
  ('part1_cnn_R1_resnet18_trial_outputs.zip','r1_best.pt'),
  ('part1_cnn_R2_frozen_search_outputs.zip','r2_best.pt'),
  ('part1_cnn_R2B_stronger_regularization_outputs.zip','r2b_best.pt'),
  ('part1_cnn_R3_nonlinear_head_outputs.zip','r3_best.pt')]:
  candidates=[n for n in names if n.startswith('checkpoints/') and Path(n).name==base]
  check(bool(candidates),'Archived experiment '+base)
  if candidates:
   with zipfile.ZipFile(io.BytesIO(z.read(candidates[0]))) as inner:
    check(any(Path(n).name==weight for n in inner.namelist()),'Archived trained weights '+weight)
 for model in ['RNN','BiLSTM','Transformer']:
  check(any(n.startswith('checkpoints/part2/') and n.endswith('/'+model+'_best.pt') for n in names),'Sentiment '+model+' weights')
 for trial in ['H64','D50','LR3e4']:
  check(any('/'+trial+'/attempt_01/best.pt' in n for n in names),'BiLSTM trial '+trial+' weights')
 for model in ['price_only','news_only','chart_only','fusion','news_only_lag1']:
  check(any(n.startswith('checkpoints/') and Path(n).name==model+'.joblib' for n in names),'Market bundle '+model)
 for name in ['logistic_baseline.joblib','majority_baseline.json','baseline_plan.json']:
  check(any('/part1/cnn_R4/baselines/' in n and Path(n).name==name for n in names),'R4 baseline '+name)
 for name in ['sp500_stocks.csv','sp500_companies.csv']:
  check(any(n.startswith('data/') and Path(n).name==name for n in names),'Fixed raw input '+name)
 for name in ['part1_finalization_Y1_R4_outputs.zip','part1_R4_basket_embeddings_outputs.zip','part2_submission_inputs.zip']:
  # Extracted layouts must be checked separately against the notebook's loader/manifest.
  check(any(n.startswith('data/') and Path(n).name==name for n in names),'Normal replay input '+name,'If extracted instead, verify the loader finds its exact manifest.')
 check(any('part1_dataset/' in n for n in names) or any(Path(n).name=='part1_vision_dataset_outputs.zip' for n in names),'Original Part1 chart dataset')
 for name in ['part1_cnn_R4_6000_inputs.zip','part1_yolo_run_C_outputs.zip']:
  check(any(Path(n).name==name for n in names),'Optional original training input '+name,'An exact extracted layout accepted by the optional cell may be supplied instead.')
 for n in sorted(names):
  if n.startswith('notebooks/') and n.endswith('.ipynb'):
   nb=json.loads(z.read(n));cells=[c for c in nb['cells'] if c['cell_type']=='code'];errors=[o for c in cells for o in c.get('outputs',[]) if o.get('output_type')=='error'];missing=[i+1 for i,c in enumerate(nb['cells']) if c['cell_type']=='code' and c.get('execution_count') is None]
   check(not errors,n+' saved errors',str(len(errors)))
   check(not missing,n+' code-cell execution counts','Unexecuted notebook cell numbers: '+str(missing))
 for n in names:
  if n.startswith('results/') and Path(n).name=='chart_embeddings.npy':
   a=np.load(io.BytesIO(z.read(n)));check(a.shape==(3745,512) and a.dtype==np.float32,'R4 embeddings shape/dtype',str((a.shape,str(a.dtype))))
 # Package presence cannot certify fresh Run All, model correctness or every optional path.
print('\nA file audit is not a clean-environment execution. Run both notebooks on CPU with training flags False, save their outputs, then audit this exact final ZIP again.')
Path('submission_verification_results.json').write_text(json.dumps(findings,indent=2))
if not all(r['pass'] for r in findings):raise SystemExit(1)

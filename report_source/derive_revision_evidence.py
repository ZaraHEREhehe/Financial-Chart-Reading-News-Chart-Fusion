from pathlib import Path
import json,hashlib,importlib.util,warnings,zipfile
from collections import Counter
import numpy as np,pandas as pd,joblib,sklearn
from sklearn.metrics import accuracy_score,f1_score,roc_auc_score,log_loss
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
R=Path('report_work/revision_sources/DL Project');P2=R/'part2_submission_inputs';P1=R/'part1_preparation_outputs';OUT=Path('report_work/revision/evidence');OUT.mkdir(parents=True,exist_ok=True)
# Frozen model predictions only: never call fit, change C, thresholds or model choice.
spec=importlib.util.spec_from_file_location('frozen_loader',P2/'market_validation/market_model_loader.py');loader=importlib.util.module_from_spec(spec);spec.loader.exec_module(loader)
rows=pd.read_csv(P2/'news/market_model_samples.csv');emb=np.load(P2/'news/chart_embeddings.npy',mmap_mode='r');ref=pd.read_csv(P2/'market_validation/market_validation_predictions.csv')
records=[];checks=[]
for name in ['majority','price_only','news_only','chart_only','fusion','news_only_lag1']:
 if name!='majority':
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always');bundle=joblib.load(P2/f'market_validation/{name}.joblib')
  assert bundle['model']==name
 for split in ['train','validation']:
  part=rows.loc[rows.split==split].copy();y=part.next_day_up.to_numpy(int)
  if name=='majority':
   pred=np.ones(len(y),dtype=int);train_up=float(rows.loc[rows.split=='train','next_day_up'].mean());prob=np.full(len(y),train_up)
  else:
   prob=loader.predict_bundle(bundle,part,emb);pred=(prob>=.5).astype(int)
  if split=='validation' and name!='majority':
   assert np.array_equal(pd.to_datetime(part.date).to_numpy(),pd.to_datetime(ref.date).to_numpy())
   delta=float(np.max(np.abs(prob-ref[name+'_probability_up'].to_numpy())))
   assert delta<1e-10,(name,delta)
   checks.append({'model':name,'max_abs_validation_probability_difference':delta,'threshold':.5,'refit':False})
  records.append({'model':name,'split':split,'days':len(y),'accuracy':accuracy_score(y,pred),'F1_up':f1_score(y,pred),'ROC_AUC':np.nan if name=='majority' else roc_auc_score(y,prob),'log_loss':log_loss(y,prob),'predicted_up_share':float(pred.mean())})
pd.DataFrame(records).to_csv(OUT/'market_train_validation_scores.csv',index=False)
(OUT/'frozen_prediction_replay.json').write_text(json.dumps({'runtime_sklearn':sklearn.__version__,'runtime_numpy':np.__version__,'checks':checks,'source':'frozen joblib bundles and saved market samples; prediction only; validation probabilities checked against original CSV','refitted':False},indent=2))
# Add descriptive word counts without changing model text/tokenization or its vocabulary.
stop=set(ENGLISH_STOP_WORDS)-{'no','not','nor','without','never'}
(OUT/'display_stopwords.json').write_text(json.dumps(sorted(stop),indent=2))
train=pd.read_csv(P2/'sentiment/train_texts.csv');import re
wordrows=[]
for label in ['negative','neutral','positive']:
 count=Counter(w for text in train.loc[train.sentiment==label,'text'] for w in re.findall(r'[a-z]+',text) if len(w)>1 and w not in stop)
 for rank,(word,n) in enumerate(sorted(count.items(),key=lambda x:(-x[1],x[0]))[:10],1):wordrows.append({'sentiment':label,'rank':rank,'word':word,'count':n})
pd.DataFrame(wordrows).to_csv(OUT/'frequent_words_without_display_stopwords.csv',index=False)
# Exact original EDA, no reconstruction from truncated HTML.
companies=pd.read_csv(P1/'selected_companies.csv');audit=pd.read_csv(P1/'company_eligibility_audit.csv');selected=audit[audit.symbol.isin(companies.symbol)]
assert len(selected)==20 and selected.eligible.all()
history=pd.read_csv(P1/'return_history_summary.csv')
(OUT/'price_eda_counts.json').write_text(json.dumps({'selected_tickers':20,'selected_trading_dates':3774,'selected_missing_ticker_days':int(selected.missing_days.sum()),'selected_bad_volume_rows':int(selected.bad_volume_rows.sum()),'selected_bad_high_low_rows':int(selected.bad_high_low_rows.sum()),'selected_nonpositive_price_rows':int(selected.nonpositive_price_rows.sum()),'selected_bad_numeric_rows':int(selected.bad_numeric_rows.sum()),'max_identical_OHLC_run':int(history.longest_identical_ohlc_run.max()),'selected_adjacent_identical_OHLC_rows':0 if history.longest_identical_ohlc_run.eq(1).all() else None,'large_move_rows':len(pd.read_csv(P1/'large_move_review.csv')),'rows_removed_for_return_magnitude':0,'constant_definition':'adjacent identical OHLC tuples; unchanged closes alone are not treated as placeholder runs'},indent=2))
# Native / existing fixed-threshold matrices have different operating points.
yroot=Path('report_work/source_extract/part1_finalization_Y1_R4_outputs/YOLO_Y1')
native=pd.read_csv(yroot/'Y1_native_confusion_matrix.csv',index_col=0);diag=pd.read_csv(yroot/'diagnostic_confusion_matrix_conf025.csv',index_col=0);images=pd.read_csv(yroot/'diagnostic_per_image_conf025.csv');pc=pd.read_csv(yroot/'Y1_native_per_class_test.csv')
assert diag.iloc[:,:8].to_numpy().sum()==4399
assert np.array_equal(diag.iloc[:,:8].sum().to_numpy(),pc.sort_values('class_id').test_boxes.to_numpy())
assert diag.iloc[:8,:].to_numpy().sum()==images.retained_predictions.sum()==4880
(OUT/'confusion_matrix_audit.json').write_text(json.dumps({'native_evaluation_conf_argument':.001,'native_evaluation_NMS_iou':.7,'native_internal_CM_cutoff':'not separately serialized; not inferred from AP floor','native_background_column':int(native.iloc[:8,8].sum()),'true_boxes':4399,'replacement_confidence':.25,'replacement_match_iou':.5,'replacement_retained_predictions':4880,'replacement_background_column':int(diag.iloc[:8,8].sum()),'replacement_background_row':int(diag.iloc[8,:8].sum()),'replacement_diagonal':int(np.trace(diag.iloc[:8,:8])),'replacement_off_diagonal':int(diag.iloc[:8,:8].to_numpy().sum()-np.trace(diag.iloc[:8,:8])),'source':'existing fixed-threshold diagnostic CSV, regenerated graphic; column totals and per-image retained counts verified; no inference or threshold search'},indent=2))
# Submitted notebook/weight/result inventory that can actually be inspected here.
notebooks=[]
for name in ['part1_vision(2).ipynb','part2_nlp_fusion(4).ipynb']:
 p=Path('upload')/name;nb=json.loads(p.read_text());code=[c for c in nb['cells'] if c['cell_type']=='code'];errors=[o for c in code for o in c.get('outputs',[]) if o.get('output_type')=='error'];notebooks.append({'file':name,'code_cells':len(code),'executed_code_cells':sum(c.get('execution_count') is not None for c in code),'saved_error_outputs':len(errors),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'new_clean_Run_All':False})
(OUT/'notebook_saved_execution_audit.json').write_text(json.dumps(notebooks,indent=2))
with zipfile.ZipFile('upload/checkpoints.zip') as z:
 assert z.testzip() is None
 pd.DataFrame([{'path':i.filename,'bytes':i.file_size} for i in z.infolist() if not i.is_dir()]).to_csv(OUT/'inspected_checkpoint_inventory.csv',index=False)
with zipfile.ZipFile('upload/results.zip') as z:
 assert z.testzip() is None
 pd.DataFrame([{'path':i.filename,'bytes':i.file_size} for i in z.infolist() if not i.is_dir()]).to_csv(OUT/'inspected_results_inventory.csv',index=False)
print(pd.DataFrame(records).round(6).to_string(index=False));print(pd.DataFrame(wordrows).to_string(index=False));print((OUT/'price_eda_counts.json').read_text());print(notebooks)

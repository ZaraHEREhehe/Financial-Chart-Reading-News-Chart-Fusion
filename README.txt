CS4045 — DEEP LEARNING FOR PERCEPTION: SEMESTER PROJECT
Financial Chart Reading and Financial News–Chart Fusion
FAST-NUCES Islamabad | BSCS | Semester 7, Section A | Fall 2026
Instructor: Dr. Ahmad Raza Shahid

1. AUTHORS AND CONTRIBUTIONS
Zara Noor Qazi — [student ID omitted]
Hareem Zia — [student ID omitted]

Zara Noor Qazi mainly worked on Part 1, and Hareem Zia reviewed and verified it.
Hareem Zia mainly worked on Part 2, and Zara Noor Qazi reviewed and verified it.
Both members contributed to both parts.

2. PROJECT OVERVIEW AND MAIN RESULTS
Part 1 detects eight rule-defined candlestick patterns and predicts next-day
price direction from chart images. Part 2 classifies financial text sentiment
and compares price-only, news-only, chart-only and fused basket-direction models.
The reported results come from the saved experiment records.

Part 1:
- Original A/B/C YOLOv8n test mAP50–95: 0.7487 / 0.6745 / 0.8262.
- Run C is the validation winner of the original controlled A/B/C study.
- Y1 is a separately labelled YOLOv8s extension, selected using validation.
  Test precision 0.7756, recall 0.8175, mAP50 0.8496, mAP50–95 0.8220;
  recent mAP50 0.8710.
- R4 ResNet18: test accuracy 55.00%, F1-up 0.4841, ROC-AUC 0.5470;
  recent accuracy 51.67%, F1-up 0.4852, ROC-AUC 0.5156.
- With 2,000 whole-date bootstrap draws over 45 test dates, R4 test accuracy
  has a 95% interval of 50.74–59.26%. Paired accuracy-difference intervals
  against both majority and logistic baselines include zero.
- R4 basket embeddings contain 3,745 rows x 512 float32 values, covering
  2010-02-16 to 2024-12-31.

Part 2:
- Selected BiLSTM sentiment test accuracy: 68.27%; macro-F1: 0.6772.
  Selection uses validation macro-F1.
- H64, D50 and LR3e4 are independent one-factor BiLSTM trials; none improves
  validation macro-F1 over the original BiLSTM.
- At threshold 0.5, every held-out market model predicts up. Test accuracy
  is 54.76% and recent accuracy is 54.11%, matching the majority reference.
- The experiments do not establish an improvement in market accuracy/F1 from
  news, charts or fusion. Paired AUC differences also do not establish a gain.

3. PROJECT STRUCTURE
Submission archive name: Financial-Chart-Reading-News-Chart-Fusion.zip

  notebooks/part1_vision.ipynb      Chart preparation, detection, CNN and embeddings
  notebooks/part2_nlp_fusion.ipynb  Sentiment, daily news features and market fusion
  data/raw/                       Fixed Classroom source datasets
  data/reproduction_inputs/       Prepared Kaggle input packages
  checkpoints/                    Model weights, preprocessing and experiment records
  results/part1/                  Detection/direction results and basket embeddings
  results/part2/                  Sentiment/fusion results and efficiency evidence
  report.pdf                      Compiled LaTeX report
  report_source/                  LaTeX source, figures and supporting evidence
  README.txt                      Project documentation
  requirements.txt                Python dependencies

The report has nine main-body pages, a separate title page, references and
supporting appendices. PDF bookmarks provide navigation. Supporting results
and saved baseline artifacts also appear in the report source bundle under
supporting_results/ and supporting_checkpoints/.

4. DATA AND CHRONOLOGICAL DESIGN
Source snapshots:
- sp500_stocks.csv and sp500_companies.csv from the fixed Classroom dataset.
- Finance News Sentiments: the original sentiment/text data has 32,583 rows.
- S&P 500 with Financial News Headlines 2008–2024: Title, Date and CP fields.
Reproduction uses the recorded snapshots, rather than subsequently updated data.

Set A (12): FTNT, TXN, TRMB, ACGL, ALL, KEY, LH, TECH, JNJ, TGT, KO, PM.
Set B (8): CRM, SWKS, BRK-B, PGR, VTRS, INCY, MDLZ, DLTR.
The four sectors are Information Technology, Financials, Health Care and
Consumer Staples. Set B does not train the Part 1 chart encoder. Basket OHLC
is the mean of eight independently rebased OHLC series; volume is summed.
The first close of each rebased series is 100.

Part 1 uses 2010–2017 for training, 2018 for validation, 2019–2020 for test,
and 2023–2024 for recent evaluation. Each complete 30-day window and following
target day remain inside their split. The original chart counts are 3,000 train,
540 validation, 540 test and 540 recent. R4 adds 3,000 training charts only.

Sentiment cleaning removes missing texts, conflicting labels, same-label
duplicates and confirmed non-English rows. The final 32,079 examples are split
into 25,663 train, 3,208 validation and 3,208 test examples. The vocabulary is
training-only, with 16,470 entries and maximum padded length 96.

Market train/validation/test/recent sizes are 1,983 / 250 / 504 / 292 trading days.
The recent target period ends on 2024-03-04. The 2021–2022 calendar remains in
the full basket and embeddings but is not used for model fitting or evaluation.

5. DEPENDENCIES AND ENVIRONMENT
The accompanying requirements.txt records Python package dependencies.
Recorded Kaggle runs used Python 3.13, PyTorch 2.11.0+cu130,
torchvision 0.26.0+cu130 and Ultralytics 8.4.210. Neural training used Tesla T4.
The recorded Python patch versions include 3.13.16 and 3.13.18.

Installation in a matching Python environment:
  python -m pip install -r requirements.txt

A kernel restart after package changes ensures the notebook imports the installed
versions. GPU reproduction uses matching torch/torchvision/CUDA builds.
The cleaner uses emoji 2.15.0; version assertions preserve the original recipe.
PyYAML, joblib and threadpoolctl use the compatible bounds in requirements.txt.
XeLaTeX is a separate system dependency for building the report.

6. DEFAULT NOTEBOOK EXECUTION
The default mode restores saved artifacts and replays checks and predictions.
Training and refitting are disabled. CPU / accelerator None is sufficient for
this mode; the completion markers do not mean that training was repeated.

Part 1 inputs:
- Fixed raw prices and company data.
- part1_dataset/ or part1_vision_dataset_outputs.zip.
- part1_finalization_Y1_R4_outputs.zip.
- part1_R4_basket_embeddings_outputs.zip.
The loader supports the matching ZIP or extracted dataset layouts.

Part 1 execution:
1. Attach these inputs to the Kaggle notebook and select accelerator None.
2. Run the notebook from its first cell with the default False values for
   RUN_FULL_IMAGE_GENERATION, RUN_ABC_TRAINING, RUN_Y1_TRAINING,
   RUN_R4_TRAINING and RUN_FROZEN_GPU_EVALUATION.
3. The final marker is PART1_CLEAN_DEMO_COMPLETE.

Sections 1–5 cover restoration, checks and data preparation; sections 6–8 cover
YOLO and reviewed failures; sections 9–12 cover the CNN, baselines, bootstrap,
resource records and embeddings; sections 13–14 discuss and export results.
Appendix A retains the original reproduction implementations.
Output root: /kaggle/working/part1_clean_artifacts
Results: /kaggle/working/part1_clean_artifacts/results

Part 2 input:
- part2_submission_inputs.zip or its matching extracted bundle. This contains
  the frozen manifest, raw/cleaned data, models, features and evaluation records.

Part 2 execution:
1. Attach this input to the Kaggle notebook and select accelerator None.
2. Run the notebook from its first cell with the default False values for
   RUN_RETRAIN_BASELINES, RUN_BILSTM_TRIALS, RUN_REFIT_MARKET,
   RUN_RECOMPUTE_BOOTSTRAP and RUN_REMEASURE_EFFICIENCY.
3. The final marker is PART2_CLEAN_DEMO_COMPLETE.

Sections 1–6 cover sentiment preparation, inference and trial comparisons;
sections 7–9 cover calendar alignment, features and market selection; sections
10–12 cover frozen market predictions, bootstrap evidence and headline shuffling;
section 13 covers efficiency; sections 14–15 discuss and export results.
Output: /kaggle/working/part2_clean/part2_submission_outputs/ and its ZIP.

Part 1 supports PART1_WORK_DIR, PART1_INPUT_DIR and PART1_RAW_DATA overrides.
Part 2 uses /kaggle/input and /kaggle/working; local execution requires adapting
these paths. The documented default environment is Kaggle.

7. ORIGINAL TRAINING AND EVALUATION MODES
Optional switches expose the recorded training and evaluation implementations.
They are separate from the default saved-result workflow. Outputs from a new
execution are separate measurements, not replacements for the reported record.

Part 1:
- RUN_FULL_IMAGE_GENERATION: original 4,620-chart generation from the saved
  rules, source data, manifest and renderer preparation.
- RUN_ABC_TRAINING: 50-epoch A/B/C YOLO runs from YAML, random initialization,
  pretrained=False and amp=False, with recorded optimizer and augmentations.
- RUN_Y1_TRAINING: Y1 extension with part1_yolo_run_C_outputs.zip or the accepted
  completed original directory supplying C's settings and checkpoint reference.
- RUN_R4_TRAINING: R1 recipe on 6,000 training charts, using
  part1_cnn_R4_6000_inputs.zip and the original chart dataset. The input contains
  the extra-window plan and recorded R1 initialization/reference.
- RUN_FROZEN_GPU_EVALUATION: frozen YOLO/CNN evaluation, baselines, scoped
  resource measurements and R4 feature export with recorded T4/runtime checks.

Archived experiments preserve the custom CNN, small-set diagnostic, S1, R1, R2,
R2B and R3 histories. The default notebook does not retrain every alternative.

Part 2:
- RUN_RETRAIN_BASELINES: original cleaning, splits, vocabulary and three
  from-scratch text models, with validation-loss early stopping.
- RUN_BILSTM_TRIALS: independent H64, D50 and LR3e4 one-factor trials.
- RUN_REFIT_MARKET: training-only scaling/PCA and five C-grid logistic searches;
  model selection uses 2018 validation log-loss.
- RUN_RECOMPUTE_BOOTSTRAP: 2,000-draw paired evaluation distributions.
- RUN_REMEASURE_EFFICIENCY: drawing, encoding and inference timings on the
  current machine, stored separately from historical timings.

Inference uses validation-best checkpoints under each recorded selection rule.
GPU nondeterminism, runtime versions and resumed training can affect a repeated
run; the saved plans and checkpoints define the reported experiment.

8. RESULTS AND SUPPORTING EVIDENCE
Part 1:
- detection_results.csv: A/B/C/Y1 test precision, recall, AP, validation selection,
  training duration and checkpoint size.
- detection_results_original_ABC.csv: the original controlled study.
- YOLO_validation_experiments.csv and CNN_validation_experiments.csv:
  exploratory validation history.
- YOLO_C/: original Run C per-class and supporting evaluation records in the
  report source bundle's supporting_results/part1/ directory.
- YOLO_Y1/: per-class counts, themes/recent/degradation, confusion matrices,
  ten predictions, five reviewed failures and timing samples.
- trend_results.csv: CNN/baseline test and recent metrics, confusion counts,
  model size and scoped timing.
- CNN_R4/: predictions, whole-date bootstrap samples, paired intervals,
  training/theme/confusion plots and resource measurements.
- chart_embeddings.npy and embedding_index.csv: the full dated 3,745 x 512
  frozen R4 basket representation and its row-to-date mapping.

Part 2:
- sentiment_results.csv: RNN, BiLSTM, Transformer and majority sentiment results.
- hyperparameter_log.csv: baseline settings and three validation-only trials.
- market_results.csv: 36 point/95%-interval rows for test and recent data.
- market_point_results.csv: sample sizes and point metrics.
- test_predictions.csv and recent_predictions.csv: day-level outcomes/scores.
- paired_differences.csv: paired model-minus-price/majority differences.
- main_vs_lag_paired_differences.csv: safer-news timing comparison.
- headline_shuffle_repeats.csv and headline_shuffle_summary.csv: 20 permutations.
- efficiency/: parameter counts, classifier fit times, upstream training times,
  drawing/inference components, sizes, protocol and 12-date replay checks.
- plots/: training curves, comparisons, confusion and architecture figures.
- review/: manually reviewed sentiment/label examples and interpretation notes.

The report source also contains the original evidence ledger, exact experiment
plans, figures, full large-move review, Run C per-class tables and revision
support tables. Numeric source CSVs retain greater precision than rounded displays.

Figure C4 uses the saved class-aware diagnostic matrix at confidence 0.25 and
matching IoU 0.50, with same-class matches first. Native AP metrics use their
recorded evaluation protocol and are distinct from this fixed-threshold plot.
Market train/validation support tables use frozen-model prediction replay;
stopword filtering is display-only EDA and does not alter model inputs.

9. CHECKPOINTS AND PREPROCESSING
Checkpoint paths used by the project layout:
  checkpoints/part1/yolo_A/best.pt
  checkpoints/part1/yolo_B/best.pt
  checkpoints/part1/yolo_C/best.pt
  checkpoints/part1/yolo_Y1/Y1/best.pt
  checkpoints/part1/cnn_R4/R4/r4_best.pt
  checkpoints/part1/cnn_R4/baselines/logistic_baseline.joblib
  checkpoints/part1/cnn_R4/baselines/majority_baseline.json
  checkpoints/part1/cnn_R4/baselines/baseline_plan.json
  checkpoints/part1/experiments/
  checkpoints/part2/original_sentiment/checkpoints/*_best.pt
  checkpoints/part2/selected_sentiment/selected_model/
  checkpoints/part2/bilstm_trials/H64/attempt_01/best.pt
  checkpoints/part2/bilstm_trials/D50/attempt_01/best.pt
  checkpoints/part2/bilstm_trials/LR3e4/attempt_01/best.pt
  checkpoints/part2/market/market_validation/

Model packages include the associated source, configuration, vocabulary, label
map and normalization recipes. The fusion.joblib bundle contains fitted chart
and news scalers, PCA32, component scaling and logistic coefficients. The five
market bundles and majority metadata preserve the complete comparison.
The report source's supporting_checkpoints/ directory contains copies of the
saved R4 baseline files.

10. SEEDS, TIMING AND LIMITATIONS
- Main random seed: 42 for training, stratified splits, bootstrap, trial plans,
  logistic/PCA fitting and headline shuffling. Renderer/window/style preparation
  also uses its recorded seed 1042 where applicable.
- Scaling, vocabulary and PCA are fitted on training data only.
- Main news uses dated-t headlines under an explicit by-close assumption.
  The safer variant shifts news by one basket trading day. Next-day headlines,
  closes and headline CP values are excluded from predictors. Date-only
  timestamps prevent establishing the main availability assumption.
- CNN bootstrap groups all 12 tickers on each date. Market comparisons pair
  the same trading days. These are not complete serial-dependence corrections;
  no multiple-test correction is applied.
- Part 1 test/recent results were inspected before later validation-selected
  alternatives. These extensions are exploratory rather than pristine
  confirmatory holdout experiments.
- Limited seeds, current-constituent survivorship bias, overlapping windows,
  rare patterns, ambiguous labels and tweet/headline mismatch limit conclusions.
- Part 1 GPU warm-call timings exclude file decoding. Part 2 timings are CPU
  component sums from 12 dates x 3 repeats, not full-dataset throughput.
  Upstream T4 training and CPU head fitting are distinct measurement scopes.
- MB = 10^6 bytes; MiB = 2^20 bytes. Serialized size is not RAM consumption.

11. LATEX REPORT BUILD
The report uses XeLaTeX and Liberation Serif. From report_source/:
  xelatex -interaction=nonstopmode -halt-on-error report.tex
  xelatex -interaction=nonstopmode -halt-on-error report.tex

The figures/ directory accompanies report.tex. The compiled report is report.pdf.
The main body is nine pages; the separate title, references and appendices are
additional. The report uses PDF bookmarks and has no navigation table, headers,
footers or printed page numbers.

12. DATASETS, EXTERNAL CODE AND AI ACKNOWLEDGMENT
Assignment: Dr. Ahmad Raza Shahid, CS4045 Semester Project, Fall 2026.
Prices: fixed Classroom copy of S&P 500 Stocks: 25 Years of Data (Updated Daily).
Sentiment: https://www.kaggle.com/datasets/antobenedetti/finance-news-sentiments
Headlines: https://www.kaggle.com/datasets/dyutidasmahaptra/s-and-p-500-with-financial-news-headlines-20082024
YOLO implementation: https://docs.ultralytics.com/models/yolov8/
ResNet reference: https://arxiv.org/abs/1512.03385
Transformer reference: https://arxiv.org/abs/1706.03762

Libraries: PyTorch/torchvision, Ultralytics, scikit-learn, NumPy/pandas,
Matplotlib/Pillow, PyYAML/joblib, emoji/langdetect/langid, threadpoolctl and IPython.
External event links supporting the large-price-move review are retained with
the Part 1 EDA records. ResNet18 uses ImageNet initialization; chart YOLO models
use random initialization. No BERT/FinBERT or external LLM API is used for model
training/inference or to translate or label the datasets.

ChatGPT assisted with planning, code generation and revision, debugging,
checks, explanations, documentation and report drafting. Both members reviewed
the work and are responsible for the submitted implementation and interpretation.

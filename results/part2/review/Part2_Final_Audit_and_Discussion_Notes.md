# Part 2 — Final audit and discussion notes

These notes summarize the uploaded result packages and a manual reading of actual sentiment errors and training examples. They are preparation material for the notebook and required LaTeX report, not a replacement for the report.

## Current status and next action

The uploaded efficiency package passed its integrity check. It contains 36 measured trials across 12 distinct dates and 12 successful replay checks. All sampled original PNG hashes matched; the maximum observed CNN embedding difference was below 0.000007, within the declared CPU/GPU tolerance. Fresh news features, lagged features, returns and final market probabilities also passed the saved replay checks.

The saved experiments, held-out evaluation, lag comparison, bootstrap comparisons, headline shuffle and scoped efficiency measurements are available. No further performance experiment is proposed. The latest complete Part 2 notebook still needs an integrated review and cleanup before submission readiness can be confirmed.

**Next action:** download the latest complete Part 2 notebook from Kaggle and upload the `.ipynb` here. It should contain the work through `PART2_EFFICIENCY_COMPLETE`. Do not rerun training or delete the exploratory records. We need the current notebook, rather than just the original sentiment-only notebook, to check its actual cells, outputs and execution order.

## Frozen sentiment results

| Model | Test accuracy | Test macro-F1 | Parameters | Recorded training seconds |
|---|---:|---:|---:|---:|
| Majority | 33.42% | 0.1670 | 0 | 0 by reference convention |
| Plain RNN | 63.31% | 0.6181 | 2,141,571 | 24.66 |
| BiLSTM | 68.27% | 0.6772 | 2,768,387 | 30.66 |
| Transformer | 67.67% | 0.6727 | 2,385,795 | 68.88 |

The original BiLSTM was selected on validation before sentiment-test scoring. Its validation macro-F1 was 0.6678. Three one-factor trials—hidden size 64, dropout 0.5 and learning rate 0.0003—did not beat it on that selection metric. The selected checkpoint was epoch 5 of an 8-epoch completed run with early stopping on validation loss. Keep the original model, trial records and validation-based selection explanation.

The BiLSTM has the highest observed test accuracy and macro-F1 among these candidates. Its small test advantage over the Transformer is descriptive, not evidence of a statistically established architecture advantage. The bidirectional recurrent representation is a plausible fit for these relatively short texts; this experiment does not prove why it won.

## Manual review of genuine sentiment errors

Rows below refer to `test_row` in the saved sentiment evaluation package. Labels are the supplied dataset labels, not newly adjudicated truth. Examples illustrate possible limitations; they do not establish which internal operation caused a prediction.

| Test row | Text or identifying excerpt | Dataset label → BiLSTM prediction | Review finding |
|---|---|---|---|
| 107 | `aap not falling getting ready for the next leg up?` | positive → negative | A genuine negation example. “Not falling” and “next leg up” suggest an optimistic reading; the prediction is consistent with failing to resolve the complete phrase. This is an interpretation, not a proven token-level cause. |
| 992 | `hedge funds have never been less bullish on public service enterprise group incorporated (peg)` | negative → positive | “Never been less bullish” expresses weak enthusiasm despite the word “bullish.” The positive prediction illustrates a difficult compositional polarity case. |
| 804 | `$pxgyf - pax global technology: a no-brainer investment. read more: business markets trading` | positive → neutral | This is an idiom/promotional-language error. “No-brainer” is not ordinary negative sentiment or a clean example of logical negation. The earlier automatic `negation` category needs this qualification in the discussion. |
| 3099 | `vistara calls for mandatory leave without pay for 3 days for senior employees` | negative → neutral | “Without pay” describes an adverse employment consequence. Recognizing the financial consequence requires context beyond treating “without” as a standalone cue. |
| 2918 | `$bam - 3 reasons brookfield is a must-own dividend-growth stock. get more info on seeking alpha:` | positive → neutral | A number occurs, but that alone does not make this a numerical-reasoning failure. “Must-own” and promotional phrasing are more relevant to the positive interpretation. |
| 2936 | `chk 6,600 weekly 20.50p bought vs. oi of 148` | negative → positive | Dense options shorthand and numbers make the intended stance difficult to interpret without trading context. This is a genuine label/prediction mismatch; we cannot infer that the model cannot calculate from this example. |
| 1993 | `bed bath & beyond cuts 2800 jobs in restructuring move` | positive → negative | Job cuts sound adverse to employees, while investors might view restructuring differently. The supplied positive label is debatable without a clear sentiment target. It does not prove that every use of “cut” should be negative. |
| 1049 | `s&p cuts russia's credit rating ... from bbb to bbb- ... capital flight and risk to investment ...` | positive → negative | A downgrade and investment risk appear adverse on the supplied text. The positive dataset label merits review. Keep the original scoring label and describe the uncertainty. |

The original six automatically selected examples were useful candidates, but their keyword categories were not definitive diagnoses. The additional rows 107 and 992 come from the complete saved error table and provide clearer examples of negation/compositional polarity. No weights, labels or reported scores were changed during this review.

### The broader error pattern

The selected BiLSTM made **1,018 errors out of 3,208 sentiment-test examples**. The confusion counts were:

| Supplied class | Predicted negative | Predicted neutral | Predicted positive |
|---|---:|---:|---:|
| Negative | 741 | 127 | 199 |
| Neutral | 112 | 896 | 61 |
| Positive | 338 | 181 | 553 |

Positive examples were often called negative: 338 such cases. This is an observed asymmetry in these test results, not proof of a particular linguistic cause. Use both aggregate confusion counts and illustrative cases; selected examples alone are not an estimate of how common each failure type is.

## Training-label review

The original `training_label_review_candidates.csv` was a keyword-based list. Most entries in that list have plausible supplied labels: falling profit labeled negative and a return from loss to profit labeled positive are sensible. We must not describe the whole list as mislabeled training data.

A further manual reading of `train_texts.csv` in `sentiment_training_outputs.zip` found these stronger candidates. Row numbers below are zero-based CSV data-row positions.

| Training row | Text | Supplied label | Assessment |
|---|---|---|---|
| 1679 | `moody's downgrades several large banks (including jp morgan chase boa and goldman sachs) on fears of "outsized losses."` | positive | Appears inconsistent with the adverse wording when read as a headline about those banks. Missing source context or the annotation target could matter; flag for review rather than assert a corrected label. |
| 3198 | `s.&p. says argentina has defaulted` | positive | Default is usually adverse in ordinary financial-news interpretation. The supplied positive label appears questionable without additional context. |
| 12871 | `beyond meat earnings beat expectations founder says it is the plant-based meat 'industry's moment'` | negative | The supplied text sounds favorable, making the negative label a review candidate. Market reaction or omitted context could differ. |
| 485 | `operating result including non-recurring items rose to eur 146mn from a loss of eur 267mn in 2009 .` | positive | A useful control: the word “loss” does not make this mislabeled. Improvement from a prior loss supports the positive label. |

These examples show apparent ambiguity or inconsistency, not a measured dataset-wide noise rate. Noisy or target-ambiguous labels can teach conflicting associations and make evaluation disagree with a reasonable reading. They may limit performance, but their exact effect has not been isolated here. Do not relabel examples after observing model errors and then claim improved held-out accuracy.

## Frozen market results and interpretation

| Model | Test accuracy | Test F1-up | Test AUC | Recent accuracy | Recent F1-up | Recent AUC |
|---|---:|---:|---:|---:|---:|---:|
| Training majority | 54.76% | 0.7077 | n/a | 54.11% | 0.7022 | n/a |
| Price-only | 54.76% | 0.7077 | 0.5126 | 54.11% | 0.7022 | 0.5333 |
| News-only | 54.76% | 0.7077 | 0.5279 | 54.11% | 0.7022 | 0.4798 |
| Chart-only | 54.76% | 0.7077 | 0.4742 | 54.11% | 0.7022 | 0.5059 |
| Fusion | 54.76% | 0.7077 | 0.4845 | 54.11% | 0.7022 | 0.5071 |
| Lagged news | 54.76% | 0.7077 | 0.5330 | 54.11% | 0.7022 | 0.5000 |

All market models predicted up on every held-out day at the fixed 0.5 threshold. Their probabilities varied slightly, explaining the AUC differences. F1-up near 0.70 is not evidence of useful direction prediction when always-up produces the same score. A constant hard decision does not require a constant probability score; the majority AUC is n/a by assignment convention.

Every market classifier selected C=0.0001 using the previously fixed 2018 validation-log-loss rule. The observed near-constant predictions are consistent with heavily regularized classifiers and a slight training up-class majority. This is a limitation of these fitted models, not proof that a different model or financial news could never help. Keep settings fixed after test inspection.

### Does news add useful prediction over price?

There is no observed accuracy or F1-up improvement. Test news-only minus price-only AUC was **+0.0153**, with paired 95% day-bootstrap interval **−0.0595 to +0.0862**. That interval includes zero, so these results do not establish an AUC gain either. Report the paired comparison, not merely two separate metric intervals.

### Does the chart embedding add information beyond returns?

There is no demonstrated benefit in these held-out results. Chart-only test AUC was **0.4742**, compared with **0.5126** for price-only. Their paired difference interval includes zero. Fusion likewise did not improve hard decisions or establish an AUC gain over price-only.

The CNN was trained on Set A during 2010–2017, overlapping the market classifier's training years. Even with different assets, shared market regimes can make training-year embeddings look more useful than later-year embeddings. The encoders and PCA/scalers were not fitted on the held-out market years; however, that does not eliminate distribution change or guarantee useful transfer. Treat temporal familiarity as a possible explanation, not an experimentally established cause.

### What did the safer timing and shuffle checks show?

The main rule assumes dated-t headlines are available by the close of t when predicting t+1. The file has no intraday timestamps, so this remains an explicit assumption. The safer rule uses the previous basket trading day's aggregated news, computed on the full trading calendar before split filtering.

Lagged news test AUC was **0.5330**, but its hard predictions still matched the majority reference. The small numerical difference versus main news is not sufficient by itself to establish a timing-rule advantage; use the saved paired main-minus-lag intervals.

Across 20 headline-content permutations, news-only test AUC averaged **0.5097**, versus **0.5279** originally; shuffle SD was **0.0197**. Fusion averaged **0.4818**, versus **0.4845** originally; SD **0.0073**. Accuracy did not change because decisions remained all-up. Counts and no-news flags were preserved, so this check probes sentiment content beyond the daily count pattern. The small ranking changes and unchanged decisions provide weak evidence for useful headline-content signal in these models. Shuffle SD is not a performance confidence interval or a significance test.

### Why could recent results differ?

Recent accuracy was **54.11%**, versus test **54.76%**. Because all predictions were up, that accuracy change reflects the actual fraction of up days. News-only AUC fell from **0.5279** to **0.4798**, while price-only rose from **0.5126** to **0.5333**. These are descriptive period comparisons; a causal regime-change claim is not supported by the current experiment.

Possible contributors include different market regimes, changing headline coverage/counts, changing vocabulary and sentiment transfer errors. The sentiment training corpus mixes tweets with news, whereas the market application uses headlines. Ticker shorthand, informal promotion and source-specific labeling can transfer poorly to concise headlines; averaging imperfect sentiment probabilities can further dilute useful signals. This is a plausible domain-mismatch explanation, not a measured decomposition of the market errors.

The 2,000-draw paired day-bootstrap intervals do not adjust for serial dependence or overlapping chart windows. Retain this limitation when discussing uncertainty. No multiplicity correction was performed.

## Verified efficiency results from your Kaggle run

| Market model | Predictor parameters including used encoders | Mean CPU component-summed ms/day | Serialized artifacts MiB |
|---|---:|---:|---:|
| Majority | 0 by reference convention | 0.00038 | 0 by reference convention |
| Price-only | 6 | 1.68 | 0.0034 |
| News-only | 2,768,393 | 9.92 | 10.5714 |
| Chart-only | 11,176,545 | 222.91 | 42.8567 |
| Fusion | 13,944,937 | 232.65 | 53.4254 |
| Lagged news | 2,768,393 | 10.45 | 10.5714 |

These are sums of measured stage intervals on a 12-date sample with three repeats, after warmup, using two CPU threads. The sample had 1–30 main-rule headlines per date, mean 11; it contains no zero-headline date. The no-headline branch remains implemented, but the measured news latency is not an estimate of average cost over all zero-headline and nonzero-headline days in the full dataset.

Chart cost includes drawing and PNG write, PNG read/resize/normalization and CNN encoding. News cost includes tokenization, padding, frozen sentiment inference and averaging. Downstream transform/classifier work is included as applicable. Prepared OHLCV windows and already-cleaned texts are in memory; initial loading, bulk cleaning and downloads are excluded. This is not a directly timed combined-process benchmark or batch throughput.

Historical selected BiLSTM training was **30.66 seconds on T4** and R4 training **861.76 seconds on T4** under their recorded scopes. Selected market fitting/preprocessing was on CPU and is recorded separately. Do not present these as one uniform hardware comparison or add shared upstream times across model rows as total project compute.

Parameter counts include the neural weights actually used at inference plus logistic coefficients/intercept. Fitted PCA/scaler state is a separate field. The original unused 513-parameter CNN binary head is excluded from predictor counts but remains in the checkpoint file size. Serialized artifact size is not RAM usage and excludes vocabulary/config/source files. Majority zero parameters/storage follows the reference convention rather than implying that storing its chosen class requires literally no bytes.

## Diagrams for the final Part 2 notebook

These describe the implemented architectures and feature flow. They still need to be placed in the cleaned notebook and rendered/exported appropriately for the LaTeX report.

### Sentiment models

```mermaid
flowchart TB
    A["Clean text → vocabulary IDs → padding and true lengths"] --> B["Learned word embeddings: 128 dimensions"]
    B --> R["RNN: 1 layer, hidden size 128"]
    B --> L["BiLSTM: 2 layers, 128 per direction"]
    B --> T["Transformer: learned positions; 2 blocks; 4 heads; FFN 256"]
    R --> RH["Final recurrent state → dropout → linear 3"]
    L --> LH["Final forward/backward states → concat → dropout → linear 3"]
    T --> TH["Padding mask → mean of real-token outputs → linear 3"]
    RH --> O["Negative / neutral / positive probabilities"]
    LH --> O
    TH --> O
```

### News and chart fusion

```mermaid
flowchart TB
    H["Dated cleaned headlines"] --> S["Frozen selected BiLSTM"]
    S --> N["Daily mean 3 probabilities + log count + no-news flag"]
    N --> NS["Training-fitted news scaler: 5 values"]
    W["30 basket candles through close t"] --> D["Fixed 640px chart renderer"]
    D --> C["Frozen R4 CNN: 512-value embedding"]
    C --> P["Training-fitted scaling → PCA 32 → component scaling"]
    NS --> J["Concatenate: 32 chart + 5 news values"]
    P --> J
    J --> F["Frozen L2 logistic fusion classifier"]
    F --> O["Probability of basket close increasing on t+1"]
```

No target, next-day close, headline-file CP or audit-only date/index column enters the predictors. The price-only reference uses five past daily returns. The safer news model shifts news by one trading day; it is a separate frozen classifier, not a post-test adjustment to fusion.

## Cleanup and submission checklist

The computational evidence is available, but these integration checks remain before calling Part 2 submission-ready:

1. Inspect the latest full notebook for duplicate installs, stale variables/paths, obsolete trial instructions, output consistency and a sensible top-to-bottom flow.
2. Keep important experiments, selection rules, limitations and all final results. Move redundant troubleshooting to the preserved archive; do not conceal weak results, label ambiguity or test-informed exploratory history.
3. Add clear numbered sections: setup/inputs; cleaning and EDA; sentiment models/training; validation trials and frozen selection; sentiment test/errors; daily news/timing; chart alignment; market fitting; held-out evaluation/paired intervals; lag/shuffle; efficiency; discussion/export.
4. Include required tables, curves, accuracy comparisons, confusion matrices, architecture/fusion diagrams and explanations of the no-news/timing rules.
5. Verify the deliverables: `part2_nlp_fusion.ipynb`, `sentiment_results.csv`, `market_results.csv`, `hyperparameter_log.csv`, selected sentiment and fusion weights, README and `requirements.txt`. Keep the fitted preprocessing with the fusion classifier.
6. Check Run All in the intended reproducible environment, with an explicit saved-artifact demo path and clearly documented optional training where appropriate. A restore-only demonstration does not replace retaining the original reproducible training implementation.
7. Finish the combined 6–10-page LaTeX report PDF, excluding references/appendices, with the required sections, contributions and outside-code/data/library/AI acknowledgments. Markdown notes are not the assignment's final report.

The latest complete Part 2 notebook is the next file needed to perform this cleanup against the actual implementation and outputs.

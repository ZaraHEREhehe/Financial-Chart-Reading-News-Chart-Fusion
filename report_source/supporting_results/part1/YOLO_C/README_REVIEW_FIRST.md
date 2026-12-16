# Run C: final detector review package

The selected weights and settings were frozen before test evaluation. No training or tuning occurs here.

Read selected_run_extended_results.csv and extended_evaluation_summary.png for the three theme subsets, recent images and fixed JPEG degradation. The clean repeat must match the saved core test within 0.0001 for P/R and both AP metrics. The robustness drop is CLEAN minus DEGRADED mAP50, in percentage points; a negative value means improvement. Themes are different stored subsets, so a score difference does not isolate a causal effect of color alone.

ten_prediction_examples contains ten seed-42 samples chosen before inspecting predictions. five_failure_examples and five_failure_cases.csv show five distinct error images chosen to cover observed error types, then larger error counts. Failures are intentionally selected examples, not a random estimate of failure frequency. The left panel shows saved ground truth; the right panel shows predictions with confidence >=0.25. Class IDs map to the legend. Red left boxes are missed truth labels; red right boxes are unmatched predictions. G/P indices identify individual boxes.

Native AP uses confidence floor 0.001, multi-label NMS, IoU-NMS 0.7, max_det 300 and the same rectangular validation geometry as the core test. The requested image size is 640; the runtime's actual padded input shape is recorded in JSON. Predictions used for the examples are captured directly from the clean native validator, then mapped back to original chart coordinates.

The native core confusion matrix uses confidence 0.001. Native summary precision/recall are reported at the framework's max-F1 operating point. The supplemental diagnostic matrix instead fixes confidence at 0.25 and match IoU at 0.50, matches same-class boxes first (important when multiple labels overlap), then matches remaining wrong classes. These matrices and P/R values therefore need not agree. Keep both; the supplemental matrix does not replace native AP or native P/R. Matrix rows are predicted classes and columns are true classes; background means unmatched boxes.

Failure explanations in CSV state observed threshold, class and overlap failures. They do not prove why the learned model failed. Inspect candle size, overlapping boxes, line thickness, multi-candle boundaries and class support before assigning likely causes. Morning/Evening Star use fewer test boxes than several other classes; this alone does not prove the cause of any individual error.

single_image_timing.json reports 10 warm-ups and 50 batch-one calls on predecoded images: network inference and the full Python call. The latter includes preprocessing/postprocessing; neither includes file loading, chart rendering or phone hardware. The original batch-16 timing is retained in detection_results.csv. The benchmark preserves multi-label NMS and the observed native padding.

The degraded images are reproducible from the original test images: RGB, LANCZOS square resize to 480, JPEG quality 30 with chroma subsampling 2, evaluated with the unchanged imgsz=640 setting. Normalized labels stay unchanged. Two original/degraded viewing pairs and all degraded hashes are included; bulk input images and label caches are excluded from this package.

Next: visually inspect the examples and failure cases, finish the detector discussion, then begin the separate CNN section. Save this ZIP and the earlier core ZIP.

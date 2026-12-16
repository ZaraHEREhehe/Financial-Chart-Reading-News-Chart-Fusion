# Financial Chart Reading and News-Chart Fusion

Deep Learning for Perception (CS4045), FAST-NUCES Islamabad, Fall 2026.

**Authors:** Zara Noor Qazi and Hareem Zia. Zara primarily developed Part 1 (chart generation and vision models) and reviewed Part 2; Hareem primarily developed Part 2 (sentiment and fusion) and reviewed Part 1. Both contributed to the project.

## Project overview
- Generate and label candlestick charts, detect eight chart patterns with YOLOv8, and evaluate ResNet18 for next-day direction.
- Compare financial sentiment models and assess whether chart and news features improve basket-direction forecasting.
- Evaluate with chronological splits, baseline comparisons, error analysis and saved results.

## Selected results
- Selected YOLOv8s detector: 84.96% test mAP@50; 82.20% test mAP@50-95.
- Selected BiLSTM sentiment model: 68.27% test accuracy; 0.6772 macro-F1.
- Forecast models did not demonstrate reliable improvement over the majority baseline.

## Repository structure
- `notebooks/`: original Part 1 and Part 2 notebooks, with cell outputs cleared for public sharing.
- `results/`: saved experimental results and plots.
- `report_source/`: LaTeX report source, figures and supporting evidence (student registration numbers omitted).
- `README.txt`: detailed reproduction and methodology notes.
- `requirements.txt`: dependencies.

The classroom datasets, training checkpoints, redundant submission ZIP and unredacted compiled academic report are not included. See the detailed README for data and reproduction requirements. This is an academic experiment, not investment advice.
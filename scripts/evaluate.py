"""Evaluation template: prints no invented metrics when trained model/data are absent."""
from pathlib import Path
root=Path(__file__).resolve().parents[1]
print('Baseline evaluation requires labelled data and a trained checkpoint.')
print('Split by original source ID before creating variants to prevent leakage.')
print('Report accuracy, precision, recall, F1 and confusion matrices separately for seen and unseen manipulation types.')

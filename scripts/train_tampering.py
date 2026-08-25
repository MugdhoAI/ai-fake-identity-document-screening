"""Training entry point deliberately kept data-driven—no fabricated weights or results."""
from pathlib import Path
def main():
    root=Path(__file__).resolve().parents[1]
    metadata=root/'datasets'/'synthetic'/'metadata.csv'
    if not metadata.exists():
        raise SystemExit('Create labelled synthetic data and metadata.csv first. Split by original_image/source_id, never by variant file.')
    print('Implement a transfer-learned ResNet18 training run here after choosing a legally appropriate labelled corpus.')
    print('Keep AI-generated-face and recompression categories exclusively in the unseen test split for the generalisation experiment.')
if __name__=='__main__': main()

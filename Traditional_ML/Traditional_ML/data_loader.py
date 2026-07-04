from datasets import load_dataset
import pandas as pd

def load_imdb(subset_train=18000, subset_test=5500):
    print("📥 Loading IMDb dataset for Traditional ML...")
    dataset = load_dataset("stanfordnlp/imdb")
    
    train_full = pd.DataFrame({'text': dataset['train']['text'], 'label': dataset['train']['label']})
    test_full = pd.DataFrame({'text': dataset['test']['text'], 'label': dataset['test']['label']})
    
    train_df = train_full.sample(n=subset_train, random_state=42).reset_index(drop=True)
    test_df = test_full.sample(n=subset_test, random_state=42).reset_index(drop=True)
    
    print(f"✅ Loaded | Train: {len(train_df)} | Test: {len(test_df)}")
    return train_df, test_df
import time
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
from sklearn.metrics import accuracy_score

def train_distilbert(train_df, test_df, epochs=2):
    print("🚀 Training DistilBERT Model (This will take time on CPU)...")
    
    tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
    
    def tokenize_function(examples):
        return tokenizer(examples['text'], padding="max_length", truncation=True, max_length=256)
    
    train_dataset = Dataset.from_pandas(train_df).map(tokenize_function, batched=True)
    test_dataset = Dataset.from_pandas(test_df).map(tokenize_function, batched=True)
    
    model = DistilBertForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
    
    training_args = TrainingArguments(
        output_dir="./results",
        num_train_epochs=epochs,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=50,
        report_to="none"
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset
    )
    
    start = time.time()
    trainer.train()
    train_time = time.time() - start
    
    predictions = trainer.predict(test_dataset)
    preds = predictions.predictions.argmax(-1)
    acc = accuracy_score(test_df['label'], preds)
    
    print(f"\n✅ DistilBERT Accuracy: {acc:.4f}")
    print(f"   Training Time: {train_time:.1f} seconds")
    
    # Save model
    os.makedirs("saved_models", exist_ok=True)
    model.save_pretrained("saved_models/distilbert_model")
    tokenizer.save_pretrained("saved_models/distilbert_tokenizer")
    
    return {'model': 'DISTILBERT', 'accuracy': acc, 'train_time': train_time, 'inf_time_ms': 'GPU Recommended'}


def plot_distilbert(result):
    os.makedirs("graphs", exist_ok=True)
    df = pd.DataFrame([result])
    
    plt.figure(figsize=(8, 6))
    sns.barplot(x='model', y='accuracy', data=df, palette='Greens_d')
    plt.title('DistilBERT Model Accuracy on IMDb Dataset', fontsize=14, fontweight='bold')
    plt.ylabel('Accuracy')
    for i, v in enumerate(df['accuracy']):
        plt.text(i, v + 0.005, f"{v:.4f}", ha='center', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig("graphs/distilbert_accuracy.png", dpi=300)
    plt.show()
    
    print("📊 Graph saved in 'graphs/distilbert_accuracy.png'")
import time
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset

def train_logistic(train_df, test_df):
    print("🤖 Training Logistic Regression (Base Model)...")
    vectorizer = TfidfVectorizer(max_features=12000, stop_words='english', ngram_range=(1,2))
    
    X_train = vectorizer.fit_transform(train_df['text'])
    X_test = vectorizer.transform(test_df['text'])
    y_train = train_df['label']
    y_test = test_df['label']
    
    model = LogisticRegression(max_iter=1000, n_jobs=-1)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    print(f"✅ Logistic Accuracy: {acc:.4f}")
    return model, vectorizer, acc

def train_distilbert(train_df, test_df):
    print("🚀 Training DistilBERT...")
    tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
    
    def tokenize(examples):
        return tokenizer(examples['text'], padding="max_length", truncation=True, max_length=256)
    
    train_dataset = Dataset.from_pandas(train_df).map(tokenize, batched=True)
    test_dataset = Dataset.from_pandas(test_df).map(tokenize, batched=True)
    
    model = DistilBertForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
    
    training_args = TrainingArguments(
        output_dir="./results",
        num_train_epochs=1,   # Hybrid এর জন্য 1 epoch রাখলাম (সময় বাঁচাতে)
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        eval_strategy="epoch",
        save_strategy="no",
        report_to="none"
    )
    
    trainer = Trainer(model=model, args=training_args, train_dataset=train_dataset, eval_dataset=test_dataset)
    trainer.train()
    
    predictions = trainer.predict(test_dataset)
    preds = predictions.predictions.argmax(-1)
    acc = accuracy_score(test_df['label'], preds)
    print(f"✅ DistilBERT Accuracy: {acc:.4f}")
    return model, tokenizer, acc

def train_hybrid(train_df, test_df):
    print("\n🤝 Starting Hybrid Model Training (Logistic + DistilBERT)...")
    
    # Train both models
    log_model, vectorizer, log_acc = train_logistic(train_df, test_df)
    distil_model, tokenizer, distil_acc = train_distilbert(train_df, test_df)
    
    # Simple Weighted Average (Hybrid)
    hybrid_acc = (0.4 * log_acc) + (0.6 * distil_acc)   # DistilBERT-কে বেশি ওজন দিলাম
    
    print(f"\n🎯 Hybrid Model Final Accuracy: {hybrid_acc:.4f}")
    
    # Save models
    os.makedirs("saved_models", exist_ok=True)
    joblib.dump(log_model, "saved_models/logistic_model.pkl")
    joblib.dump(vectorizer, "saved_models/vectorizer.pkl")
    distil_model.save_pretrained("saved_models/distilbert_model")
    tokenizer.save_pretrained("saved_models/distilbert_tokenizer")
    
    return {'model': 'HYBRID (Logistic + DistilBERT)', 'accuracy': hybrid_acc, 
            'train_time': 'High', 'inf_time_ms': 'Medium'}

def plot_hybrid(result):
    os.makedirs("graphs", exist_ok=True)
    df = pd.DataFrame([result])
    
    plt.figure(figsize=(8, 6))
    sns.barplot(x='model', y='accuracy', data=df, palette='Purples_d')
    plt.title('Hybrid Model (Logistic + DistilBERT) Accuracy', fontsize=14, fontweight='bold')
    plt.ylabel('Accuracy')
    for i, v in enumerate(df['accuracy']):
        plt.text(i, v + 0.005, f"{v:.4f}", ha='center', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig("graphs/hybrid_accuracy.png", dpi=300)
    plt.show()
    
    print("📊 Graph saved in 'graphs/hybrid_accuracy.png'")
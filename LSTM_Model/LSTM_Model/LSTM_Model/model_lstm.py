import time
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from transformers import BertTokenizer
from sklearn.metrics import accuracy_score

class IMDBDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            padding='max_length',
            truncation=True,
            max_length=self.max_len,
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(self.labels[idx], dtype=torch.long)
        }

class BiLSTMModel(nn.Module):
    def __init__(self, vocab_size=30522, embedding_dim=128, hidden_dim=256, num_layers=2, dropout=0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers=num_layers, 
                           batch_first=True, bidirectional=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim * 2, 128)
        self.fc2 = nn.Linear(128, 2)
        self.relu = nn.ReLU()

    def forward(self, input_ids, attention_mask=None):
        embedded = self.embedding(input_ids)
        lstm_out, _ = self.lstm(embedded)
        lstm_out = self.dropout(lstm_out[:, -1, :])
        out = self.relu(self.fc1(lstm_out))
        out = self.fc2(out)
        return out

def train_lstm_model(train_df, test_df, epochs=3, batch_size=32):
    print("🚀 Training BiLSTM Model (Deep Version)...")
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    
    train_dataset = IMDBDataset(train_df['text'].tolist(), train_df['label'].values, tokenizer)
    test_dataset = IMDBDataset(test_df['text'].tolist(), test_df['label'].values, tokenizer)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size*2, shuffle=False)
    
    model = BiLSTMModel()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    start_time = time.time()
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch in train_loader:
            optimizer.zero_grad()
            outputs = model(batch['input_ids'])
            loss = criterion(outputs, batch['labels'])
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/{epochs} - Loss: {total_loss/len(train_loader):.4f}")
    
    train_time = time.time() - start_time
    
    # Evaluation
    model.eval()
    preds = []
    with torch.no_grad():
        for batch in test_loader:
            outputs = model(batch['input_ids'])
            preds.extend(outputs.argmax(dim=1).tolist())
    
    acc = accuracy_score(test_df['label'].values, preds)
    print(f"\n✅ BiLSTM Final Accuracy: {acc:.4f}")
    print(f"   Training Time: {train_time:.1f} seconds")
    
    # Save Model
    os.makedirs("saved_models", exist_ok=True)
    torch.save(model.state_dict(), "saved_models/bilstm_model.pth")
    
    return {'model': 'BiLSTM', 'accuracy': acc, 'train_time': train_time, 'inf_time_ms': 'Medium'}


def plot_lstm_results(result):
    """Plot Graph"""
    os.makedirs("graphs", exist_ok=True)
    df = pd.DataFrame([result])
    
    plt.figure(figsize=(8, 6))
    sns.barplot(x='model', y='accuracy', data=df, palette='Blues_d')
    plt.title('BiLSTM Model Accuracy on IMDb Dataset', fontsize=14, fontweight='bold')
    plt.ylabel('Accuracy')
    plt.ylim(0.4, 1.0)
    
    for i, v in enumerate(df['accuracy']):
        plt.text(i, v + 0.01, f"{v:.4f}", ha='center', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig("graphs/bilstm_accuracy.png", dpi=300)
    plt.show()
    
    print("📊 Graph saved in 'graphs/bilstm_accuracy.png'")
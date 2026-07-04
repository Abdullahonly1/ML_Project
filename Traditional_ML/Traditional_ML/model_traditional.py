import time
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score

def train_traditional_model(train_df, test_df, model_name="logistic"):
    print(f"\n🤖 Training {model_name.upper()} Model...")
    
    vectorizer = TfidfVectorizer(max_features=15000, stop_words='english', ngram_range=(1,2))
    
    X_train = vectorizer.fit_transform(train_df['text'])
    X_test = vectorizer.transform(test_df['text'])
    y_train = train_df['label']
    y_test = test_df['label']
    
    if model_name == "nb":
        model = MultinomialNB()
    elif model_name == "svm":
        model = LinearSVC(max_iter=3000, C=1.0)
    else:  # logistic
        model = LogisticRegression(max_iter=1000, n_jobs=-1, C=1.0)
    
    start = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start
    
    start = time.time()
    y_pred = model.predict(X_test)
    inf_time = (time.time() - start) / len(y_test) * 1000
    
    acc = accuracy_score(y_test, y_pred)
    
    print(f"✅ {model_name.upper()} Accuracy: {acc:.4f}")
    print(f"   Training Time : {train_time:.2f} sec")
    print(f"   Inference Time: {inf_time:.3f} ms/sample")
    
    return {'model': model_name.upper(), 'accuracy': acc, 'train_time': train_time, 'inf_time_ms': round(inf_time, 3)}


def run_all_traditional():
    from data_loader import load_imdb
    train_df, test_df = load_imdb()
    
    results = []
    for m in ["nb", "logistic", "svm"]:
        res = train_traditional_model(train_df, test_df, m)
        results.append(res)
    
    df = pd.DataFrame(results)
    df.to_csv("traditional_ml_results.csv", index=False)
    
    print("\n=== Traditional ML Final Results ===")
    print(df)
    
    # ==================== GRAPH ====================
    os.makedirs("graphs", exist_ok=True)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x='model', y='accuracy', data=df, palette='viridis')
    plt.title('Traditional ML Models Accuracy Comparison', fontsize=14, fontweight='bold')
    plt.ylabel('Accuracy')
    plt.xlabel('Model')
    
    for i, v in enumerate(df['accuracy']):
        plt.text(i, v + 0.005, f"{v:.4f}", ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig("graphs/accuracy_comparison.png", dpi=300)
    plt.show()
    
    print("📊 Graph saved in 'graphs/accuracy_comparison.png'")
    return df
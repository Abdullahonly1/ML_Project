from model_hybrid import train_hybrid, plot_hybrid
from data_loader import load_imdb

if __name__ == "__main__":
    print("=== Hybrid Model Training Started ===\n")
    
    train_df, test_df = load_imdb(subset_train=15000, subset_test=5000)
    
    result = train_hybrid(train_df, test_df)
    
    df = pd.DataFrame([result])
    df.to_csv("hybrid_results.csv", index=False)
    
    plot_hybrid(result)
    
    print("\n🎉 Hybrid Model Training Completed!")
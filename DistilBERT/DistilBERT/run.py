from model_distilbert import train_distilbert, plot_distilbert
from data_loader import load_imdb

if __name__ == "__main__":
    print("=== DistilBERT Training Started ===\n")
    
    train_df, test_df = load_imdb()
    
    result = train_distilbert(train_df, test_df, epochs=2)
    
    df = pd.DataFrame([result])
    df.to_csv("distilbert_results.csv", index=False)
    
    plot_distilbert(result)
    
    print("\n🎉 DistilBERT Training Completed!")
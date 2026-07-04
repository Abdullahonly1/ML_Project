from model_lstm import train_lstm_model, plot_lstm_results
from data_loader import load_imdb
import pandas as pd

if __name__ == "__main__":
    print("=== BiLSTM Model Training Started ===\n")
    
    train_df, test_df = load_imdb(subset_train=14000, subset_test=5500)
    
    result = train_lstm_model(train_df, test_df, epochs=3)
    
    df = pd.DataFrame([result])
    df.to_csv("lstm_results.csv", index=False)
    
    # Plot Graph
    plot_lstm_results(result)
    
    print("\n🎉 LSTM Training + Graph Completed!")
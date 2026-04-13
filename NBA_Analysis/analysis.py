import pandas as pd
import numpy as np
import sqlite3
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import joblib
import os

DB_PATH = "data/nba.db"


def load_data():
    conn = sqlite3.connect(DB_PATH)
    player_df = pd.read_sql("SELECT * FROM player_stats", conn)
    team_df = pd.read_sql("SELECT * FROM team_stats", conn) if 'team_stats' in pd.read_sql(
        "SELECT name FROM sqlite_master WHERE type='table'", conn)['name'].values else pd.DataFrame()
    games_df = pd.read_sql("SELECT * FROM game_logs", conn) if 'game_logs' in pd.read_sql(
        "SELECT name FROM sqlite_master WHERE type='table'", conn)['name'].values else pd.DataFrame()
    conn.close()
    return player_df, team_df, games_df


def compute_efficiency(df):
    """计算简化效率值"""
    df["efficiency"] = (df["points"] + df["rebounds"] + df["assists"] +
                        df["steals"] + df["blocks"]) - (df["fg_pct"] * df["games"] * 0.1)
    if df["efficiency"].std() != 0:
        df["efficiency"] = df["efficiency"] / df["efficiency"].std()
    else:
        df["efficiency"] = 0
    return df


def player_clustering(df, n_clusters=5):
    features = ["points", "rebounds", "assists", "steals", "blocks", "efficiency"]
    X = df[features].dropna()
    if len(X) == 0:
        df["cluster"] = -1
        return df
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    df_clustered = df.copy()
    df_clustered.loc[X.index, "cluster"] = clusters
    df_clustered["cluster"] = df_clustered["cluster"].fillna(-1).astype(int)
    os.makedirs("models", exist_ok=True)
    joblib.dump(kmeans, "models/kmeans_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    return df_clustered


def main():
    player_df, team_df, games_df = load_data()
    if player_df.empty:
        print("错误：没有球员数据，请先运行 import_real_data.py")
        return

    player_df = compute_efficiency(player_df)
    player_df = player_clustering(player_df, n_clusters=5)

    conn = sqlite3.connect(DB_PATH)
    player_df.to_sql("player_analysis", conn, if_exists="replace", index=False)
    conn.close()
    print("分析完成，聚类结果已保存至 player_analysis 表")


if __name__ == "__main__":
    main()
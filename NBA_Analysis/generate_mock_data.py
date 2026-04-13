import sqlite3
import pandas as pd
import numpy as np
import os

DB_PATH = "data/nba.db"

def generate_mock_data():
    os.makedirs("data", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)

    np.random.seed(42)
    # 真实球队缩写
    teams = ['ATL', 'BOS', 'BKN', 'CHA', 'CHI', 'CLE', 'DAL', 'DEN', 'DET', 'GSW',
             'HOU', 'IND', 'LAC', 'LAL', 'MEM', 'MIA', 'MIL', 'MIN', 'NOP', 'NYK',
             'OKC', 'ORL', 'PHI', 'PHX', 'POR', 'SAC', 'SAS', 'TOR', 'UTA', 'WAS']

    # ========== 1. 模拟球员赛季数据 ==========
    players = [f"Player_{i}" for i in range(1, 101)]
    player_data = []
    for i, p in enumerate(players):
        player_data.append({
            "player_id": i+1,
            "player_name": p,
            "team": np.random.choice(teams),
            "games": np.random.randint(10, 82),
            "minutes": np.random.uniform(10, 36),
            "points": np.random.uniform(5, 30),
            "rebounds": np.random.uniform(2, 15),
            "assists": np.random.uniform(1, 10),
            "steals": np.random.uniform(0.5, 2.5),
            "blocks": np.random.uniform(0.2, 2.0),
            "fg_pct": np.random.uniform(0.35, 0.55),
            "three_pct": np.random.uniform(0.30, 0.45),
            "ft_pct": np.random.uniform(0.70, 0.90),
            "season": "2023-24"
        })
    player_df = pd.DataFrame(player_data)
    player_df.to_sql("player_stats", conn, if_exists="replace", index=False)
    print(f"✅ 模拟球员数据：{len(player_df)} 名球员")

    # ========== 2. 模拟球队数据 ==========
    team_data = []
    for t in teams:
        team_data.append({
            "team_id": abs(hash(t)) % 10000,
            "team_name": t,
            "games": 82,
            "points": np.random.uniform(100, 120),
            "rebounds": np.random.uniform(40, 50),
            "assists": np.random.uniform(20, 30),
            "steals": np.random.uniform(6, 10),
            "blocks": np.random.uniform(4, 8),
            "fg_pct": np.random.uniform(0.44, 0.48),
            "season": "2023-24"
        })
    team_df = pd.DataFrame(team_data)
    team_df.to_sql("team_stats", conn, if_exists="replace", index=False)
    print(f"✅ 模拟球队数据：{len(team_df)} 支球队")

    # ========== 3. 模拟薪资数据 ==========
    salary_data = []
    for p in players:
        salary_data.append({
            "player_name": p,
            "salary_usd": np.random.randint(1_000_000, 40_000_000),
            "season_start": 2023
        })
    salary_df = pd.DataFrame(salary_data)
    salary_df.to_sql("salaries", conn, if_exists="replace", index=False)
    salary_df.to_csv("data/salaries_2024.csv", index=False)
    print(f"✅ 模拟薪资数据：{len(salary_df)} 条记录")

    conn.close()
    print("数据库 data/nba.db 已准备就绪！")

if __name__ == "__main__":
    generate_mock_data()
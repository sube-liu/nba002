import sqlite3
import pandas as pd
import os

DB_PATH = "data/nba.db"


def export():
    os.makedirs("data_csv", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)

    # 导出 player_analysis 表（球员聚类结果）
    df_player = pd.read_sql("SELECT * FROM player_analysis", conn)
    df_player.to_csv("data_csv/player_analysis.csv", index=False)

    # 导出 schedule 表（赛程）
    df_schedule = pd.read_sql("SELECT date, home_team, home_score, away_team, away_score FROM schedule", conn)
    df_schedule.to_csv("data_csv/schedule.csv", index=False)

    conn.close()
    print("导出完成！CSV 文件已保存到 data_csv/ 目录")


if __name__ == "__main__":
    export()
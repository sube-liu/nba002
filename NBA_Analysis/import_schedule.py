import pandas as pd
import sqlite3
import os

DB_PATH = "data/nba.db"


def import_schedule():
    # 优先使用 basketball.csv（一行一场比赛）
    csv_file = "basketball.csv"
    if not os.path.exists(csv_file):
        print(f"错误：找不到 {csv_file}，请确保文件在项目根目录")
        return

    df = pd.read_csv(csv_file)
    print("basketball.csv 列名:", df.columns.tolist())

    # 检查必要列是否存在
    required_cols = ['Date', 'Visitor/Neutral', 'PTS', 'Home/Neutral', 'PTS.1']
    if not all(col in df.columns for col in required_cols):
        print("缺少必要列，请检查 CSV 格式")
        return

    df = df[required_cols].copy()
    df.columns = ['date', 'away_team', 'away_score', 'home_team', 'home_score']
    df['date'] = pd.to_datetime(df['date']).dt.strftime('%Y-%m-%d')

    # 确保数据框不为空
    if df.empty:
        print("没有数据可导入")
        return

    os.makedirs("data", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    df.to_sql("schedule", conn, if_exists="replace", index=False)
    conn.close()
    print(f"成功导入 {len(df)} 场比赛日程")


if __name__ == "__main__":
    import_schedule()
import pandas as pd
import sqlite3
import os

DB_PATH = "data/nba.db"
CSV_PATH = "basketball.csv"   # 你的文件名

def import_games():
    if not os.path.exists(CSV_PATH):
        print(f"错误：找不到 {CSV_PATH}，请将文件放在项目根目录")
        return

    df = pd.read_csv(CSV_PATH, encoding='utf-8')
    # 选择需要的列（根据你上传的 CSV 结构）
    df = df[['Date', 'Visitor/Neutral', 'PTS', 'Home/Neutral', 'PTS.1']].copy()
    df.columns = ['date', 'away_team', 'away_score', 'home_team', 'home_score']

    # 解析赛季（跨年处理）
    df['date_obj'] = pd.to_datetime(df['date'])
    df['year'] = df['date_obj'].dt.year
    df['month'] = df['date_obj'].dt.month
    df['season'] = df.apply(
        lambda x: f"{x['year']-1}-{x['year']}" if x['month'] < 7 else f"{x['year']}-{x['year']+1}",
        axis=1
    )

    game_logs = []
    for _, row in df.iterrows():
        # 主队记录
        game_logs.append({
            'game_id': f"{row['date']}_{row['home_team']}",
            'season_id': row['season'],
            'team_id': abs(hash(row['home_team'])) % 10000,
            'team': row['home_team'],
            'matchup': f"{row['home_team']} vs {row['away_team']}",
            'win_loss': 'W' if row['home_score'] > row['away_score'] else 'L',
            'points': row['home_score'],
            'plus_minus': row['home_score'] - row['away_score'],
            'season': row['season']
        })
        # 客队记录
        game_logs.append({
            'game_id': f"{row['date']}_{row['away_team']}",
            'season_id': row['season'],
            'team_id': abs(hash(row['away_team'])) % 10000,
            'team': row['away_team'],
            'matchup': f"{row['away_team']} @ {row['home_team']}",
            'win_loss': 'W' if row['away_score'] > row['home_score'] else 'L',
            'points': row['away_score'],
            'plus_minus': row['away_score'] - row['home_score'],
            'season': row['season']
        })

    games_df = pd.DataFrame(game_logs)
    os.makedirs("data", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    games_df.to_sql("game_logs", conn, if_exists="replace", index=False)
    conn.close()
    print(f"比赛数据导入成功！共 {len(games_df)} 条记录。")

if __name__ == "__main__":
    import_games()
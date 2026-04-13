import pandas as pd
import sqlite3
import os

DB_PATH = "data/nba.db"


def import_player_per_game(file_path):
    df = pd.read_csv(file_path)
    print(f"正在处理球员数据文件: {file_path}")
    print(f"原始列名: {list(df.columns)}")

    # 直接使用原始列名，重命名为系统需要的字段
    col_map = {
        'Player_ID': 'player_id',  # 直接使用原始ID
        'Player': 'player_name',
        'Team': 'team',
        'GamesPlayed': 'games',
        'MinutesPlayed': 'minutes',
        'PointsPerGame': 'points',
        'TotalReboundsPerGame': 'rebounds',
        'AssistsPerGame': 'assists',
        'StealsPerGame': 'steals',
        'BlocksPerGame': 'blocks',
        'FieldGoalPercentPerGame': 'fg_pct',
        'FreeThrowPercentPerGame': 'ft_pct'
    }

    # 计算三分命中率
    if 'ThreePointFieldGoalsPerGame' in df.columns and 'ThreePointFieldGoalAttemptsPerGame' in df.columns:
        df['three_pct'] = df['ThreePointFieldGoalsPerGame'] / df['ThreePointFieldGoalAttemptsPerGame']
        df['three_pct'] = df['three_pct'].fillna(0).replace([float('inf'), -float('inf')], 0)
        col_map['three_pct'] = 'three_pct'

    # 只重命名存在的列
    existing_cols = {k: v for k, v in col_map.items() if k in df.columns}
    df = df.rename(columns=existing_cols)

    # 确保所有必需列都存在（缺失的补0）
    required_cols = ['player_id', 'player_name', 'team', 'games', 'minutes',
                     'points', 'rebounds', 'assists', 'steals', 'blocks',
                     'fg_pct', 'three_pct', 'ft_pct']
    for col in required_cols:
        if col not in df.columns:
            df[col] = 0

    # 添加赛季列
    df['season'] = '2023-24'

    # 数据类型转换
    numeric_cols = ['games', 'minutes', 'points', 'rebounds', 'assists',
                    'steals', 'blocks', 'fg_pct', 'three_pct', 'ft_pct']
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    # 过滤出场次数少于10场的球员
    df = df[df['games'] >= 10]

    # 只保留需要的列，避免重复
    df = df[required_cols + ['season']]

    print(f"成功处理 {len(df)} 名球员数据")
    return df


def import_results(file_path):
    df = pd.read_csv(file_path)
    print(f"\n正在处理比赛结果文件: {file_path}")
    print(f"列名: {list(df.columns)}")

    game_logs = []
    for _, row in df.iterrows():
        is_home = row['HomeAway'] == True
        team = row['Team']
        opponent = row['Opponent']
        points = row['Points']
        opp_points = row['OppPoints']
        win_loss = 'W' if points > opp_points else 'L'
        plus_minus = points - opp_points
        game_id = row['Game_ID']
        matchup = f"{team} vs {opponent}" if is_home else f"{team} @ {opponent}"

        date_obj = pd.to_datetime(row['Date'])
        year = date_obj.year
        month = date_obj.month
        season = f"{year - 1}-{year}" if month < 7 else f"{year}-{year + 1}"

        game_logs.append({
            'game_id': game_id,
            'season': season,
            'team': team,
            'win_loss': win_loss,
            'points': points,
            'plus_minus': plus_minus,
            'matchup': matchup
        })

    games_df = pd.DataFrame(game_logs)
    print(f"成功处理 {len(games_df)} 条比赛记录")
    return games_df


def main():
    os.makedirs("data", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)

    # 导入球员数据
    if os.path.exists('NBA_Per_Game.csv'):
        player_df = import_player_per_game('NBA_Per_Game.csv')
        if not player_df.empty:
            player_df.to_sql("player_stats", conn, if_exists="replace", index=False)
            print(f"球员数据表创建成功，共 {len(player_df)} 行")
    else:
        print("未找到 NBA_Per_Game.csv")

    # 导入比赛数据
    if os.path.exists('NBA_Results.csv'):
        games_df = import_results('NBA_Results.csv')
        if not games_df.empty:
            games_df.to_sql("game_logs", conn, if_exists="replace", index=False)
            print(f"比赛日志表创建成功，共 {len(games_df)} 行")
    else:
        print("未找到 NBA_Results.csv，跳过比赛数据导入")

    conn.close()
    print("数据导入完成！")


if __name__ == "__main__":
    main()
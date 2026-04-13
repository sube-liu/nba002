import sqlite3

DB_PATH = "data/nba.db"

conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()
cursor.execute("""
    SELECT date, home_team, away_team 
    FROM schedule 
    WHERE home_team='Atlanta Hawks' OR away_team='Atlanta Hawks' 
    LIMIT 10
""")
rows = cursor.fetchall()
for row in rows:
    print(row)
conn.close()
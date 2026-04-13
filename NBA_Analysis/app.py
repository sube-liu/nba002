import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import os
from sklearn.decomposition import PCA

# 获取当前脚本所在目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 聚类映射
CLUSTER_MAP = {0: '潜力待发掘', 1: '进攻组织者', 2: '防守悍将', 3: '全能型球员', 4: '篮板精英'}


def get_cluster_name(c): return CLUSTER_MAP.get(c, str(c))


st.set_page_config(page_title="NBA数据分析系统", layout="wide")

# 红蓝白主题CSS
st.markdown("""
<style>
    .stApp { background-color: #f0f8ff; }
    [data-testid="stSidebar"] { background-color: #c8102e; }
    [data-testid="stSidebar"] * { color: white; }
    .main .block-container {
        background-color: white;
        padding: 2rem;
        border-radius: 15px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
        margin-top: 1rem;
    }
    h1, h2, h3 { color: #003366; }
    .stButton button {
        background-color: #c8102e;
        color: white;
        border-radius: 5px;
        border: none;
    }
    .stButton button:hover { background-color: #a00c24; }
    .stMetric { background-color: #f8f9fa; padding: 0.5rem; border-radius: 8px; }
    div[data-testid="stDataFrame"] { border: 1px solid #ddd; border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

st.sidebar.title("导航")
page = st.sidebar.radio("选择页面",
                        ["主页", "赛程", "球队详细数据", "球员数据查询与雷达图", "球员类型分布", "球队攻防效率"])


# ---------------------------- 数据加载（健壮版） ----------------------------
@st.cache_resource
def load_player_data():
    file_path = os.path.join(BASE_DIR, "player_analysis.csv")
    if not os.path.exists(file_path):
        # 列出当前目录下的所有csv文件，帮助调试
        try:
            files = [f for f in os.listdir(BASE_DIR) if f.endswith('.csv')]
        except:
            files = []
        st.error(
            f"❌ 找不到文件: {file_path}\n当前目录下的CSV文件: {files}\n请确保已将 player_analysis.csv 上传到应用根目录。")
        return pd.DataFrame()
    df = pd.read_csv(file_path)
    df['cluster_name'] = df['cluster'].apply(get_cluster_name)
    return df


@st.cache_resource
def load_schedule():
    file_path = os.path.join(BASE_DIR, "schedule.csv")
    if not os.path.exists(file_path):
        try:
            files = [f for f in os.listdir(BASE_DIR) if f.endswith('.csv')]
        except:
            files = []
        st.error(f"❌ 找不到文件: {file_path}\n当前目录下的CSV文件: {files}\n请确保已将 schedule.csv 上传到应用根目录。")
        return pd.DataFrame()
    df = pd.read_csv(file_path)
    df['date_obj'] = pd.to_datetime(df['date'])

    def get_season(dt):
        year = dt.year
        if dt.month >= 10:
            return f"{year}-{str(year + 1)[-2:]}"
        else:
            return f"{year - 1}-{str(year)[-2:]}"

    df['season'] = df['date_obj'].apply(get_season)
    return df


# 球队各赛季场均数据
def get_team_season_avg(team):
    schedule_df = load_schedule()
    if schedule_df.empty:
        return pd.DataFrame()
    games = schedule_df[(schedule_df['home_team'] == team) | (schedule_df['away_team'] == team)].copy()
    if games.empty:
        return pd.DataFrame()

    def get_points(row):
        if row['home_team'] == team:
            return row['home_score']
        else:
            return row['away_score']

    def get_opp_points(row):
        if row['home_team'] == team:
            return row['away_score']
        else:
            return row['home_score']

    games['points'] = games.apply(get_points, axis=1)
    games['opp_points'] = games.apply(get_opp_points, axis=1)
    season_stats = games.groupby('season').agg(
        avg_points=('points', 'mean'),
        avg_opp_points=('opp_points', 'mean')
    ).reset_index()
    return season_stats


# 球队总得分和总失分（饼图）
def get_team_total_points(team):
    schedule_df = load_schedule()
    if schedule_df.empty:
        return 0, 0
    games = schedule_df[(schedule_df['home_team'] == team) | (schedule_df['away_team'] == team)].copy()
    if games.empty:
        return 0, 0
    total_points = 0
    total_opp_points = 0
    for _, row in games.iterrows():
        if row['home_team'] == team:
            total_points += row['home_score']
            total_opp_points += row['away_score']
        else:
            total_points += row['away_score']
            total_opp_points += row['home_score']
    return total_points, total_opp_points


# ---------------------------- 主页：NBA球队地域分布图 ----------------------------
NBA_TEAMS_DATA = {
    'CA': [
        {'team': 'Golden State Warriors',
         'intro': '1946年成立于费城，1962年迁至旧金山。近年来崛起为联盟强队，斯蒂芬·库里、克莱·汤普森等球星带领球队多次夺得NBA总冠军。共获得7次NBA总冠军。'},
        {'team': 'Los Angeles Lakers',
         'intro': '1947年成立于明尼阿波利斯，1960年迁至洛杉矶。队史巨星云集，包括乔治·迈肯、埃尔文·约翰逊、科比·布莱恩特、沙奎尔·奥尼尔等。共获得17次NBA总冠军。'},
        {'team': 'Los Angeles Clippers',
         'intro': '1970年成立于布法罗，1984年迁至洛杉矶。历史上多次搬迁，近年来在克里斯·保罗、布雷克·格里芬等球星带领下成为西部劲旅。尚未获得NBA总冠军。'},
        {'team': 'Sacramento Kings',
         'intro': '1948年成立于罗切斯特，1985年迁至萨克拉门托。是NBA历史最悠久的球队之一，队名经过多次变更。曾在2000年代初期由克里斯·韦伯等球星带领打出华丽进攻。共获得1次NBA总冠军（1951年）。'}
    ],
    'TX': [
        {'team': 'Dallas Mavericks',
         'intro': '1980年成立于达拉斯。在德克·诺维茨基的带领下，于2011年夺得队史首个NBA总冠军。近年来卢卡·东契奇成为球队新核心。'},
        {'team': 'Houston Rockets',
         'intro': '1967年成立于圣地亚哥，1971年迁至休斯顿。曾在哈基姆·奥拉朱旺带领下夺得1994年和1995年两连冠。姚明、詹姆斯·哈登等球星也曾在此效力。共获得2次NBA总冠军。'},
        {'team': 'San Antonio Spurs',
         'intro': '1967年成立于达拉斯，1973年迁至圣安东尼奥。在格雷格·波波维奇执教下，由蒂姆·邓肯、托尼·帕克、马努·吉诺比利组成的“GDP”组合夺得5次NBA总冠军（1999, 2003, 2005, 2007, 2014）。'}
    ],
    'NY': [
        {'team': 'New York Knicks',
         'intro': '1946年成立于纽约。是NBA的创始球队之一。曾在威利斯·里德、帕特里克·尤因等球星带领下进入总决赛，但仅于1970年和1973年获得过2次NBA总冠军。'},
        {'team': 'Brooklyn Nets',
         'intro': '1967年成立于纽约，最初是ABA球队。1976年加入NBA。球队历史上曾拥有朱利叶斯·欧文、贾森·基德等球星。尚未获得NBA总冠军。近年来凯文·杜兰特、凯里·欧文等球星曾效力于此。'}
    ],
    'FL': [
        {'team': 'Miami Heat',
         'intro': '1988年成立于迈阿密。在德怀恩·韦德、勒布朗·詹姆斯、克里斯·波什“三巨头”带领下，于2006年、2012年、2013年三夺NBA总冠军。帕特·莱利作为球队总裁打造了铁血文化。'},
        {'team': 'Orlando Magic',
         'intro': '1989年成立于奥兰多。曾在沙奎尔·奥尼尔和安芬尼·哈达威、德怀特·霍华德等球星带领下两度闯入总决赛（1995年、2009年），但均未夺冠。'}
    ],
    'IL': [{'team': 'Chicago Bulls',
            'intro': '1966年成立于芝加哥。在迈克尔·乔丹的带领下，1990年代两次完成三连冠伟业（1991-1993, 1996-1998），共获得6次NBA总冠军。斯科蒂·皮蓬、德里克·罗斯等球星也曾在此效力。'}],
    'PA': [{'team': 'Philadelphia 76ers',
            'intro': '1946年成立于锡拉丘兹，1963年迁至费城。曾用名锡拉丘兹民族队。在威尔特·张伯伦、朱利叶斯·欧文、阿伦·艾弗森等球星带领下，共获得3次NBA总冠军（1955, 1967, 1983）。'}],
    'OH': [{'team': 'Cleveland Cavaliers',
            'intro': '1970年成立于克利夫兰。在勒布朗·詹姆斯的带领下，于2016年夺得队史首个NBA总冠军，成为NBA历史上首支在总决赛1-3落后下逆转的球队。'}],
    'MI': [{'team': 'Detroit Pistons',
            'intro': '1948年成立于韦恩堡，1957年迁至底特律。曾是“坏孩子军团”和“活塞五虎”的代表，分别在1989、1990年及2004年夺得NBA总冠军，共获得3次NBA总冠军。'}],
    'GA': [{'team': 'Atlanta Hawks',
            'intro': '1946年成立于莫林，1968年迁至亚特兰大。历史上曾拥有鲍勃·佩蒂特、多米尼克·威尔金斯等球星。仅在1958年获得过1次NBA总冠军（当时在圣路易斯）。'}],
    'MA': [{'team': 'Boston Celtics',
            'intro': '1946年成立于波士顿。是NBA的创始球队之一。在比尔·拉塞尔、拉里·伯德、保罗·皮尔斯等传奇球星的带领下，共获得17次NBA总冠军，与湖人并列历史第一。'}],
    'CO': [{'team': 'Denver Nuggets',
            'intro': '1967年成立于丹佛，最初是ABA球队。1976年加入NBA。在尼古拉·约基奇的带领下，于2023年夺得队史首个NBA总冠军。'}],
    'AZ': [{'team': 'Phoenix Suns',
            'intro': '1968年成立于菲尼克斯。曾在查尔斯·巴克利、史蒂夫·纳什等MVP球星的带领下多次闯入总决赛，但均未能夺冠。2021年再次闯入总决赛，遗憾告负。'}],
    'OR': [{'team': 'Portland Trail Blazers',
            'intro': '1970年成立于波特兰。在比尔·沃顿、克莱德·德雷克斯勒、达米安·利拉德等球星的带领下，于1977年获得队史唯一一次NBA总冠军。'}],
    'UT': [{'team': 'Utah Jazz',
            'intro': '1974年成立于新奥尔良，1979年迁至盐湖城。在约翰·斯托克顿和卡尔·马龙的带领下，曾于1997年和1998年连续两年闯入总决赛，均负于芝加哥公牛。尚未获得NBA总冠军。'}],
    'WI': [{'team': 'Milwaukee Bucks',
            'intro': '1968年成立于密尔沃基。在卡里姆·阿卜杜尔·贾巴尔、扬尼斯·阿德托昆博等球星的带领下，分别于1971年和2021年夺得NBA总冠军，共获得2次总冠军。'}],
    'MN': [{'team': 'Minnesota Timberwolves',
            'intro': '1989年成立于明尼阿波利斯。队史球星包括凯文·加内特、凯文·乐福、卡尔-安东尼·唐斯等。尚未获得NBA总冠军。'}],
    'OK': [{'team': 'Oklahoma City Thunder',
            'intro': '1967年成立于西雅图，原名西雅图超音速队，2008年迁至俄克拉荷马城并更名。曾在1979年以超音速队名获得1次NBA总冠军。迁址后，在凯文·杜兰特、拉塞尔·威斯布鲁克等球星带领下成为西部劲旅。'}],
    'TN': [{'team': 'Memphis Grizzlies',
            'intro': '1995年成立于温哥华，2001年迁至孟菲斯。队名源于加拿大西部的代表性动物“大灰熊”。队史球星包括保罗·加索尔、扎克·兰多夫、马克·加索尔等。尚未获得NBA总冠军。'}],
    'IN': [{'team': 'Indiana Pacers',
            'intro': '1967年成立于印第安纳波利斯，最初是ABA球队。1976年加入NBA。在雷吉·米勒时代曾多次打入东部决赛，但从未获得NBA总冠军。'}],
    'NC': [{'team': 'Charlotte Hornets',
            'intro': '1988年成立于夏洛特，2002年迁至新奥尔良，2014年重新在夏洛顿组建。队史球星包括拉里·约翰逊、阿朗佐·莫宁等。尚未获得NBA总冠军。'}],
    'LA': [{'team': 'New Orleans Pelicans',
            'intro': '2002年成立于新奥尔良，前身为夏洛特黄蜂。队史球星包括克里斯·保罗、安东尼·戴维斯、蔡恩·威廉森等。尚未获得NBA总冠军。'}],
    'DC': [{'team': 'Washington Wizards',
            'intro': '1961年成立于芝加哥，原名芝加哥包装工队，后多次更名搬迁，1973年迁至华盛顿并更名为华盛顿子弹队，1997年更名为华盛顿奇才。曾在1978年获得1次NBA总冠军（当时为子弹队）。'}],
    'ON': [{'team': 'Toronto Raptors',
            'intro': '1995年成立于多伦多，是NBA唯一一支非美国本土球队。在科怀·伦纳德的带领下，于2019年夺得队史首个NBA总冠军。队史球星包括文斯·卡特、克里斯·波什、德马尔·德罗赞等。'}]
}

all_states = ['AL', 'AK', 'AZ', 'AR', 'CA', 'CO', 'CT', 'DE', 'FL', 'GA',
              'HI', 'ID', 'IL', 'IN', 'IA', 'KS', 'KY', 'LA', 'ME', 'MD',
              'MA', 'MI', 'MN', 'MS', 'MO', 'MT', 'NE', 'NV', 'NH', 'NJ',
              'NM', 'NY', 'NC', 'ND', 'OH', 'OK', 'OR', 'PA', 'RI', 'SC',
              'SD', 'TN', 'TX', 'UT', 'VT', 'VA', 'WA', 'WV', 'WI', 'WY']


def create_team_map():
    state_list = list(NBA_TEAMS_DATA.keys())
    n = len(state_list)
    colorscale = [[0, '#e0e0e0']]
    color_palette = px.colors.qualitative.Set2
    for idx, state in enumerate(state_list):
        norm_val = (idx + 1) / (n + 1)
        color = color_palette[idx % len(color_palette)]
        colorscale.append([norm_val, color])

    data = []
    for state in all_states:
        if state in NBA_TEAMS_DATA:
            idx = state_list.index(state)
            z_val = (idx + 1) / (n + 1)
            team_str = "<br>".join([t['team'] for t in NBA_TEAMS_DATA[state]])
        else:
            z_val = 0
            team_str = ''
        data.append({'state': state, 'z': z_val, 'teams': team_str})
    df_map = pd.DataFrame(data)

    fig = go.Figure(data=go.Choropleth(
        locations=df_map['state'],
        locationmode='USA-states',
        z=df_map['z'],
        colorscale=colorscale,
        showscale=False,
        hovertext=df_map['teams'],
        hoverinfo='location+text',
        marker_line_color='rgba(0,0,0,0.2)',
        marker_line_width=0.6
    ))
    fig.update_layout(
        title=dict(text='NBA球队地域分布', x=0.5, font=dict(size=22, color='#003366')),
        geo=dict(
            scope='usa',
            projection=dict(type='albers usa'),
            showland=True,
            landcolor='rgb(245, 245, 245)',
            showlakes=True,
            lakecolor='rgb(180, 216, 230)',
            showocean=True,
            oceancolor='rgb(210, 230, 245)',
            showcountries=False,
            subunitcolor='rgba(0,0,0,0.1)',
            countrycolor='rgba(0,0,0,0.1)'
        ),
        height=550,
        margin=dict(l=0, r=0, t=40, b=0)
    )
    return fig


# ---------------------------- 页面内容 ----------------------------
if page == "主页":
    st.markdown("""
    <div style="text-align: center; padding: 1rem;">
        <h1>🏀 NBA 球员/球队数据分析可视化</h1>
        <p style="font-size: 1.2rem;">数据来源：真实球员统计数据 (2017-20赛季)</p>
        <p>本系统提供球员聚类分析、能力雷达图、球队攻防效率对比、赛程查询等功能。</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("🗺️ NBA球队地域分布")
    fig_map = create_team_map()

    if 'selected_state' not in st.session_state:
        st.session_state.selected_state = None

    selected_points = st.plotly_chart(fig_map, use_container_width=True, on_select="rerun")

    if selected_points and selected_points.selection and len(selected_points.selection.points) > 0:
        clicked_point = selected_points.selection.points[0]
        clicked_state = clicked_point['location']
        st.session_state.selected_state = clicked_state

    if st.session_state.selected_state and st.session_state.selected_state in NBA_TEAMS_DATA:
        state = st.session_state.selected_state
        teams = NBA_TEAMS_DATA[state]
        st.markdown("---")
        st.subheader(f"📋 {state} 州球队简介")
        cols = st.columns(len(teams))
        for i, team_info in enumerate(teams):
            with cols[i]:
                st.markdown(f"#### {team_info['team']}")
                st.write(team_info['intro'])
    elif st.session_state.selected_state:
        st.markdown("---")
        st.info("该州没有NBA球队，请点击有球队的州份查看详情。")

elif page == "赛程":
    st.header("📅 本赛季比赛赛程")
    schedule_df = load_schedule()
    if schedule_df.empty:
        st.info("暂无比赛数据")
    else:
        min_date = schedule_df['date_obj'].min().date()
        max_date = schedule_df['date_obj'].max().date()
        date_range = st.date_input("选择日期范围", [min_date, max_date], min_value=min_date, max_value=max_date)
        if len(date_range) == 2:
            start_date, end_date = date_range
            mask = (schedule_df['date_obj'].dt.date >= start_date) & (schedule_df['date_obj'].dt.date <= end_date)
            schedule_df = schedule_df[mask]
        all_teams = sorted(set(schedule_df['home_team'].unique()) | set(schedule_df['away_team'].unique()))
        selected_team = st.selectbox("筛选球队（主队或客队）", ["全部球队"] + all_teams)
        if selected_team != "全部球队":
            schedule_df = schedule_df[
                (schedule_df['home_team'] == selected_team) | (schedule_df['away_team'] == selected_team)]
        st.dataframe(schedule_df[['date', 'home_team', 'home_score', 'away_team', 'away_score']].rename(columns={
            'date': '日期', 'home_team': '主队', 'home_score': '主队得分',
            'away_team': '客队', 'away_score': '客队得分'
        }), use_container_width=True)

elif page == "球队详细数据":
    st.header("🏀 球队详细数据")
    schedule_df = load_schedule()
    if schedule_df.empty:
        st.error("没有比赛日程数据，请先导入 schedule 表。")
    else:
        all_teams = sorted(set(schedule_df['home_team'].unique()) | set(schedule_df['away_team'].unique()))
        selected_team = st.selectbox("选择球队", all_teams)

        st.subheader(f"{selected_team} 各赛季场均得分/失分对比")
        season_stats = get_team_season_avg(selected_team)
        if not season_stats.empty:
            fig_season = go.Figure()
            fig_season.add_trace(go.Scatter(
                x=season_stats['season'], y=season_stats['avg_points'],
                mode='lines+markers', name='场均得分', line=dict(color='blue', width=2),
                marker=dict(size=10)
            ))
            fig_season.add_trace(go.Scatter(
                x=season_stats['season'], y=season_stats['avg_opp_points'],
                mode='lines+markers', name='场均失分', line=dict(color='red', width=2),
                marker=dict(size=10)
            ))
            fig_season.update_layout(
                xaxis_title="赛季",
                yaxis_title="场均分数",
                legend_title="指标",
                hovermode="x unified"
            )
            st.plotly_chart(fig_season, use_container_width=True)
        else:
            st.warning(f"未找到 {selected_team} 的比赛数据")

        st.subheader(f"{selected_team} 总得分与总失分比例")
        total_pts, total_opp = get_team_total_points(selected_team)
        if total_pts + total_opp > 0:
            fig_pie = go.Figure(data=[go.Pie(
                labels=['总得分', '总失分'],
                values=[total_pts, total_opp],
                marker=dict(colors=['#003366', '#c8102e']),
                hole=0.4
            )])
            fig_pie.update_layout(title=f"{selected_team} 赛季总得分/失分占比")
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.info("无比赛数据，无法绘制饼图")

elif page == "球员数据查询与雷达图":
    st.header("🔍 球员数据查询与雷达图")
    player_df = load_player_data()
    if player_df.empty:
        st.error("球员数据不存在，请先运行 analysis.py 生成 player_analysis 表")
    else:
        st.subheader("球员筛选与能力雷达图")
        teams = sorted(player_df["team"].unique())
        selected_team = st.selectbox("选择球队", ["全部球队"] + teams, key="team_select_radar")
        if selected_team == "全部球队":
            team_filtered = player_df
        else:
            team_filtered = player_df[player_df["team"] == selected_team]
        avail_types = sorted(team_filtered["cluster"].unique())
        type_map = {get_cluster_name(c): c for c in avail_types}
        type_names = ["全部类型"] + list(type_map.keys())
        selected_type_name = st.selectbox("球员类型", type_names, key="type_select_radar")
        if selected_type_name == "全部类型":
            final_df = team_filtered
        else:
            final_df = team_filtered[team_filtered["cluster"] == type_map[selected_type_name]]
        player_list = final_df["player_name"].unique()
        if len(player_list) == 0:
            st.warning("无符合条件球员")
        else:
            selected_player = st.selectbox("选择球员", player_list, key="player_select_radar")
            if selected_player:
                row = final_df[final_df["player_name"] == selected_player].iloc[0]
                col1, col2, col3 = st.columns(3)
                col1.metric("得分", f"{row['points']:.1f}")
                col2.metric("篮板", f"{row['rebounds']:.1f}")
                col3.metric("助攻", f"{row['assists']:.1f}")
                col4, col5, col6 = st.columns(3)
                col4.metric("抢断", f"{row['steals']:.1f}")
                col5.metric("盖帽", f"{row['blocks']:.1f}")
                col6.metric("效率值", f"{row['efficiency']:.2f}")
                metrics = {k: row[k] for k in ['points', 'rebounds', 'assists', 'steals', 'blocks', 'efficiency']}
                max_vals = {k: player_df[k].max() for k in metrics}
                for k in max_vals:
                    if max_vals[k] == 0: max_vals[k] = 1
                scores = {k: (metrics[k] / max_vals[k]) * 100 for k in metrics}
                fig = go.Figure(data=go.Scatterpolar(
                    r=list(scores.values()), theta=list(scores.keys()), fill='toself',
                    name=selected_player, line_color='#1f77b4'))
                fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                                  title=f"{selected_player} 能力雷达图（百分制）")
                st.plotly_chart(fig, use_container_width=True)
                st.write(f"**所属球队**: {row['team']} | **球员类型**: {row['cluster_name']}")

        st.subheader("📋 球员详细数据与球队贡献分布")
        st.markdown("#### 高级筛选")
        col_filter1, col_filter2 = st.columns(2)
        with col_filter1:
            all_cluster_names = sorted(player_df['cluster_name'].unique())
            selected_clusters_filter = st.multiselect("球员类型", all_cluster_names, default=all_cluster_names)
        with col_filter2:
            all_teams = sorted(player_df["team"].unique())
            filter_team = st.selectbox("筛选球队", ["全部球队"] + all_teams, key="team_select_table")

        st.markdown("##### 数值区间筛选（支持滑动范围）")
        col_num1, col_num2, col_num3 = st.columns(3)
        with col_num1:
            points_range = st.slider("得分", min_value=0.0, max_value=float(player_df['points'].max()),
                                     value=(0.0, float(player_df['points'].max())), step=0.5)
            rebounds_range = st.slider("篮板", min_value=0.0, max_value=float(player_df['rebounds'].max()),
                                       value=(0.0, float(player_df['rebounds'].max())), step=0.5)
        with col_num2:
            assists_range = st.slider("助攻", min_value=0.0, max_value=float(player_df['assists'].max()),
                                      value=(0.0, float(player_df['assists'].max())), step=0.5)
            steals_range = st.slider("抢断", min_value=0.0, max_value=float(player_df['steals'].max()),
                                     value=(0.0, float(player_df['steals'].max())), step=0.1)
        with col_num3:
            blocks_range = st.slider("盖帽", min_value=0.0, max_value=float(player_df['blocks'].max()),
                                     value=(0.0, float(player_df['blocks'].max())), step=0.1)
            efficiency_range = st.slider("效率值", min_value=float(player_df['efficiency'].min()),
                                         max_value=float(player_df['efficiency'].max()),
                                         value=(float(player_df['efficiency'].min()),
                                                float(player_df['efficiency'].max())), step=0.1)

        filtered_table = player_df.copy()
        if filter_team != "全部球队":
            filtered_table = filtered_table[filtered_table['team'] == filter_team]
        if selected_clusters_filter:
            filtered_table = filtered_table[filtered_table['cluster_name'].isin(selected_clusters_filter)]
        filtered_table = filtered_table[
            (filtered_table['points'] >= points_range[0]) & (filtered_table['points'] <= points_range[1]) &
            (filtered_table['rebounds'] >= rebounds_range[0]) & (filtered_table['rebounds'] <= rebounds_range[1]) &
            (filtered_table['assists'] >= assists_range[0]) & (filtered_table['assists'] <= assists_range[1]) &
            (filtered_table['steals'] >= steals_range[0]) & (filtered_table['steals'] <= steals_range[1]) &
            (filtered_table['blocks'] >= blocks_range[0]) & (filtered_table['blocks'] <= blocks_range[1]) &
            (filtered_table['efficiency'] >= efficiency_range[0]) & (
                        filtered_table['efficiency'] <= efficiency_range[1])
            ]

        display_cols = ["player_name", "team", "games", "points", "rebounds", "assists",
                        "steals", "blocks", "efficiency", "cluster_name"]
        st.dataframe(filtered_table[display_cols].rename(columns={'cluster_name': '球员类型'}),
                     use_container_width=True)

        if filter_team != "全部球队" and not filtered_table.empty:
            st.subheader(f"{filter_team} 球员贡献分布（当前筛选结果）")
            top_players = filtered_table.nlargest(10, 'points')['player_name'].tolist()
            pie_df = filtered_table[filtered_table['player_name'].isin(top_players)]
            if not pie_df.empty:
                col_pie1, col_pie2 = st.columns(2)
                fig_points = go.Figure(data=[go.Pie(labels=pie_df['player_name'], values=pie_df['points'], hole=0.3)])
                fig_points.update_layout(title="场均得分占比 (Top10)")
                col_pie1.plotly_chart(fig_points, use_container_width=True)
                fig_reb = go.Figure(data=[go.Pie(labels=pie_df['player_name'], values=pie_df['rebounds'], hole=0.3)])
                fig_reb.update_layout(title="场均篮板占比 (Top10)")
                col_pie2.plotly_chart(fig_reb, use_container_width=True)
                col_pie3, col_pie4 = st.columns(2)
                fig_ast = go.Figure(data=[go.Pie(labels=pie_df['player_name'], values=pie_df['assists'], hole=0.3)])
                fig_ast.update_layout(title="场均助攻占比 (Top10)")
                col_pie3.plotly_chart(fig_ast, use_container_width=True)
                fig_stl = go.Figure(data=[go.Pie(labels=pie_df['player_name'], values=pie_df['steals'], hole=0.3)])
                fig_stl.update_layout(title="场均抢断占比 (Top10)")
                col_pie4.plotly_chart(fig_stl, use_container_width=True)
                fig_blk = go.Figure(data=[go.Pie(labels=pie_df['player_name'], values=pie_df['blocks'], hole=0.3)])
                fig_blk.update_layout(title="场均盖帽占比 (Top10)")
                st.plotly_chart(fig_blk, use_container_width=True)
            else:
                st.info("当前筛选结果无球员数据")

elif page == "球员类型分布":
    st.header("📊 球员类型分布（PCA降维）")
    player_df = load_player_data()
    if player_df.empty:
        st.error("球员数据不存在")
    else:
        features = ["points", "rebounds", "assists", "steals", "blocks", "efficiency"]
        X = player_df[features].dropna()
        if len(X) <= 1:
            st.warning("数据不足")
        else:
            pca = PCA(n_components=2)
            comps = pca.fit_transform(X)
            plot_df = player_df.loc[X.index].copy()
            plot_df["pca1"] = comps[:, 0]
            plot_df["pca2"] = comps[:, 1]
            fig = px.scatter(plot_df, x="pca1", y="pca2", color="cluster_name",
                             hover_data=["player_name", "team", "points", "rebounds", "assists"],
                             title="球员类型分布（颜色代表聚类）")
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("📈 聚类分析结果")
            cluster_means = player_df.groupby('cluster_name')[features].mean().round(2)
            cluster_counts = player_df['cluster_name'].value_counts()
            st.markdown("#### 各球员类型平均数据")
            st.dataframe(cluster_means, use_container_width=True)
            st.markdown("#### 各类型球员数量")
            st.bar_chart(cluster_counts)
            st.markdown("#### 🔍 分析结论")
            if '进攻组织者' in cluster_means.index:
                st.write("- **进攻组织者**：通常拥有较高的助攻和得分，是球队的进攻发起点。")
            if '防守悍将' in cluster_means.index:
                st.write("- **防守悍将**：抢断和盖帽数据突出，篮板能力较强，是防守端的核心。")
            if '全能型球员' in cluster_means.index:
                st.write("- **全能型球员**：各项指标均衡，没有明显短板，能够从多方面影响比赛。")
            if '篮板精英' in cluster_means.index:
                st.write("- **篮板精英**：篮板数据遥遥领先，内线统治力强。")
            if '潜力待发掘' in cluster_means.index:
                st.write("- **潜力待发掘**：各项数据较低，但年轻或出场时间有限，具有成长空间。")
            st.info("以上分类基于KMeans聚类算法，特征包括得分、篮板、助攻、抢断、盖帽和效率值。")

elif page == "球队攻防效率":
    st.header("🏆 球队攻防效率（动态赛季对比）")
    schedule_df = load_schedule()
    if schedule_df.empty:
        st.info("暂无比赛数据")
    else:
        all_games = []
        for _, row in schedule_df.iterrows():
            all_games.append({
                'team': row['home_team'],
                'points': row['home_score'],
                'opp_points': row['away_score'],
                'season': row['season']
            })
            all_games.append({
                'team': row['away_team'],
                'points': row['away_score'],
                'opp_points': row['home_score'],
                'season': row['season']
            })
        games_df = pd.DataFrame(all_games)
        season_stats = games_df.groupby(['team', 'season']).agg(
            offense=('points', 'mean'),
            defense=('opp_points', 'mean')
        ).reset_index()
        seasons = sorted(season_stats['season'].unique())
        if len(seasons) == 0:
            st.warning("无赛季数据")
        else:
            fig = go.Figure()
            for i, s in enumerate(seasons):
                df_s = season_stats[season_stats['season'] == s]
                fig.add_trace(go.Scatter(
                    x=df_s['offense'], y=df_s['defense'],
                    mode='markers+text',
                    text=df_s['team'],
                    textposition="top center",
                    name=str(s),
                    visible=(i == 0)
                ))
            steps = []
            for i, s in enumerate(seasons):
                steps.append(dict(
                    method="update",
                    args=[{"visible": [j == i for j in range(len(seasons))]}],
                    label=str(s)
                ))
            fig.update_layout(
                sliders=[dict(active=0, steps=steps)],
                xaxis_title="场均得分",
                yaxis_title="场均失分",
                yaxis=dict(autorange='reversed'),
                title="各赛季球队攻防对比（使用滑块切换赛季）"
            )
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("球队攻防综合数据（多赛季平均）")
            overall_stats = season_stats.groupby('team').agg(
                offense=('offense', 'mean'),
                defense=('defense', 'mean')
            ).reset_index()
            overall_stats['net_rating'] = overall_stats['offense'] - overall_stats['defense']
            st.dataframe(
                overall_stats[['team', 'offense', 'defense', 'net_rating']]
                .rename(columns={'team': '球队', 'offense': '场均得分', 'defense': '场均失分', 'net_rating': '净胜分'})
                .sort_values('净胜分', ascending=False),
                use_container_width=True
            )

            st.subheader("📈 攻防分析结论")
            best_offense = overall_stats.loc[overall_stats['offense'].idxmax()]
            best_defense = overall_stats.loc[overall_stats['defense'].idxmin()]
            best_net = overall_stats.loc[overall_stats['net_rating'].idxmax()]
            st.write(f"- **进攻火力最强**：{best_offense['team']}（场均 {best_offense['offense']:.1f} 分）")
            st.write(f"- **防守最坚固**：{best_defense['team']}（场均失 {best_defense['defense']:.1f} 分）")
            st.write(f"- **净效率最高**：{best_net['team']}（净胜 {best_net['net_rating']:.1f} 分）")
            st.write("- **一般规律**：场均得分高的球队通常失分也偏高（攻强守弱），反之亦然。净效率更能反映球队真实实力。")
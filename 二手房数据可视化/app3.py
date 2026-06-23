import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
from sklearn.linear_model import LinearRegression
import base64
import os
import json

st.set_page_config(
    page_title="南京二手房数据大屏",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ============================================================
# 读取本地图片并转为 Base64（支持 JPG/PNG）
# ============================================================
def get_img_base64(path):
    if not os.path.exists(path):
        st.error(f"❌ 背景图片未找到：{path}，请将图片放在 app.py 同级目录下")
        return None
    with open(path, "rb") as f:
        data = f.read()
    ext = os.path.splitext(path)[1].lower()
    mime = "image/jpeg" if ext in [".jpg", ".jpeg"] else "image/png"
    b64 = base64.b64encode(data).decode()
    return f"data:{mime};base64,{b64}"

img_data_url = get_img_base64("house.jpg")

if img_data_url:
    bg_css = f"""
    .stApp {{
        background-image: 
            linear-gradient(rgba(0, 0, 0, 0.7), rgba(0, 0, 0, 0.7)),
            url("{img_data_url}") !important;
        background-size: cover !important;
        background-position: center !important;
        background-repeat: no-repeat !important;
        background-attachment: fixed !important;
    }}
    """
else:
    bg_css = """
    .stApp {
        background: #1a1410 !important;
    }
    """

# ============================================================
# 自定义 CSS —— 增强发光边框
# ============================================================
st.markdown(f"""
<style>
    html, body, .stApp {{
        height: 100% !important;
        overflow: hidden !important;
        margin: 0 !important;
        padding: 0 !important;
    }}
    {bg_css}
    .main .block-container {{
        max-width: 100% !important;
        padding: 0.15rem 0.8rem !important;
        height: 100vh !important;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }}
    ::-webkit-scrollbar {{ display: none; }}
    * {{ scrollbar-width: none; }}

    h1, h2, h3, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {{
        color: #f0d5b0 !important;
        font-weight: 600 !important;
        letter-spacing: 0.5px;
        margin: 0.04rem 0 !important;
        padding: 0 !important;
        text-shadow: 0 0 20px rgba(200,148,106,0.15);
    }}
    .stMetricValue {{
        color: #ffffff !important;
        font-size: 1.8rem !important;
        font-weight: 700 !important;
        line-height: 1.2 !important;
    }}
    .stMetricLabel {{
        color: #b8a898 !important;
        font-size: 0.65rem !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }}
    /* 卡片和图表容器 — 增强金色发光边框 */
    .stMetric, .stPlotlyChart, .stAlert, .stSuccess, .stInfo {{
        background: rgba(30, 22, 16, 0.75) !important;
        border: 1px solid rgba(200, 148, 106, 0.8) !important;          /* 更亮边框 */
        border-radius: 12px !important;
        padding: 4px 10px !important;
        box-shadow: 
            0 0 20px rgba(200, 148, 106, 0.3),                         /* 外发光 */
            inset 0 0 15px rgba(200, 148, 106, 0.08) !important;      /* 内发光 */
        backdrop-filter: blur(4px);
        transition: box-shadow 0.3s, transform 0.2s, border-color 0.3s;
        margin-bottom: 0.08rem !important;
    }}
    .stMetric:hover, .stPlotlyChart:hover {{
        box-shadow: 
            0 0 35px rgba(200, 148, 106, 0.5),
            inset 0 0 20px rgba(200, 148, 106, 0.15) !important;
        border-color: rgba(200, 148, 106, 1) !important;
        transform: translateY(-2px);
    }}
    .stSidebar {{
        background: rgba(20,15,12,0.9) !important;
        border-right: 1px solid rgba(200,148,106,0.2) !important;
        backdrop-filter: blur(12px);
    }}
    .stButton button {{
        background: linear-gradient(135deg, #c8946a, #b07d55) !important;
        color: #1a1410 !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.2rem 1rem !important;
        box-shadow: 0 4px 15px rgba(200,148,106,0.25) !important;
        transition: all 0.3s ease !important;
        font-size: 0.7rem !important;
    }}
    .stButton button:hover {{
        background: linear-gradient(135deg, #dba87a, #c8946a) !important;
        transform: translateY(-2px) scale(1.02);
    }}
    hr {{
        border: none !important;
        height: 1px !important;
        background: linear-gradient(to right, transparent, rgba(200,148,106,0.3), transparent) !important;
        margin: 0.08rem 0 !important;
        box-shadow: 0 0 12px rgba(200,148,106,0.08);
    }}
    .stCaption, .stMarkdown .stCaption {{
        color: #b0a090 !important;
        font-size: 0.55rem !important;
        font-style: italic;
        padding-top: 2px;
        border-top: 1px solid rgba(200,148,106,0.08);
        margin-top: 1px;
        letter-spacing: 0.3px;
    }}
    .stMultiSelect label {{
        color: #d0c4b8 !important;
        font-size: 0.75rem !important;
    }}
</style>
""", unsafe_allow_html=True)

# ============================================================
# 加载数据
# ============================================================
@st.cache_data
def load_data():
    return pd.read_csv('ershoufang_clean.csv')

df = load_data()
scatter_sample = df.sample(n=min(5000, len(df)), random_state=42) if len(df) > 5000 else df

# ============================================================
# 侧边栏控件
# ============================================================
default_regions = sorted(df['所在区域'].unique())
default_rooms = sorted(df['室'].dropna().unique().astype(int))
min_price, max_price = int(df['总价'].min()), int(df['总价'].max())

with st.sidebar:
    st.header("🔍 筛选")
    selected_regions = st.multiselect("区域", options=sorted(df['所在区域'].unique()), default=default_regions)
    selected_price_range = st.slider("总价（万元）", min_price, max_price, (min_price, max_price))
    selected_rooms = st.multiselect("室数", options=sorted(df['室'].dropna().unique().astype(int)), default=default_rooms)

filtered_df = df[
    (df['所在区域'].isin(selected_regions)) &
    (df['总价'].between(selected_price_range[0], selected_price_range[1])) &
    (df['室'].isin(selected_rooms))
]

if len(filtered_df) == 0:
    st.warning("无匹配数据，请调整筛选条件")
    st.stop()

scatter_data = filtered_df.sample(n=min(5000, len(filtered_df)), random_state=42) if len(filtered_df) > 5000 else filtered_df

# ============================================================
# 侧边栏剩余内容
# ============================================================
with st.sidebar:
    st.divider()
    st.subheader("🔮 估算器")
    if len(filtered_df) > 10:
        X = filtered_df[['建筑面积']].values
        y = filtered_df['总价'].values
        model = LinearRegression().fit(X, y)
        input_area = st.number_input("面积（㎡）", min_value=20.0, max_value=float(filtered_df['建筑面积'].max()), value=90.0, step=5.0)
        pred = model.predict([[input_area]])[0]
        st.success(f"💰 {pred:.0f} 万元")
    else:
        st.info("数据不足")
    st.divider()
    csv = filtered_df.to_csv(index=False).encode('utf-8-sig')
    st.download_button("📥 导出CSV", data=csv, file_name='data.csv', mime='text/csv')
    st.divider()
    with st.expander("📅 挂牌趋势 (按月份)", expanded=False):
        monthly = filtered_df.groupby('挂牌月份').size().reset_index(name='数量')
        if not monthly.empty:
            fig_trend = px.line(monthly, x='挂牌月份', y='数量', title=None, markers=True,
                                color_discrete_sequence=['#c8946a'])
            fig_trend.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                                    font_color='#d0c4b8', height=140, margin=dict(l=10,r=10,t=10,b=10),
                                    yaxis_showgrid=False, xaxis_showgrid=False)
            st.plotly_chart(fig_trend, width='stretch', config={'displayModeBar': False})
            st.caption("年底（11-12月）为挂牌高峰")
        else:
            st.info("无数据")

# ============================================================
# 大屏主布局
# ============================================================
col_title, col_kpi1, col_kpi2, col_kpi3, col_kpi4 = st.columns([1.5, 1, 1, 1, 1])
with col_title:
    st.markdown("## 🏠 南京二手房 · 数据大屏")
with col_kpi1:
    st.metric("总房源", f"{len(filtered_df):,}")
with col_kpi2:
    st.metric("平均总价", f"{filtered_df['总价'].mean():.1f}万")
with col_kpi3:
    st.metric("平均单价", f"{filtered_df['单价'].mean():.0f}元/㎡")
with col_kpi4:
    st.metric("平均面积", f"{filtered_df['建筑面积'].mean():.1f}㎡")

st.divider()

# --- 第二行（3列，高度160px） ---
row1_col1, row1_col2, row1_col3 = st.columns(3)
with row1_col1:
    st.subheader("📍 区域均价")
    region_price = filtered_df.groupby('所在区域')['单价'].mean().sort_values().reset_index()
    fig1 = px.bar(region_price, x='单价', y='所在区域', orientation='h',
                  color='单价', color_continuous_scale=['#e8c8a0','#c8946a','#b07d55'],
                  title=None)
    fig1.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                       font_color='#d0c4b8', height=160, margin=dict(l=10,r=10,t=10,b=10),
                       coloraxis_showscale=False, yaxis_showgrid=False, xaxis_showgrid=False)
    fig1.update_xaxes(tickformat=".0f")
    st.plotly_chart(fig1, width='stretch', config={'displayModeBar': False})
    st.caption("鼓楼、建邺领先，江宁/浦口价格友好")

with row1_col2:
    st.subheader("📊 总价分布")
    fig2 = px.histogram(filtered_df, x='总价', nbins=30, title=None,
                        color_discrete_sequence=['#c8946a'])
    fig2.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                       font_color='#d0c4b8', height=160, margin=dict(l=10,r=10,t=10,b=10),
                       yaxis_showgrid=False, xaxis_showgrid=False)
    fig2.update_xaxes(tickformat=".0f")
    st.plotly_chart(fig2, width='stretch', config={'displayModeBar': False})
    st.caption("主流总价集中在150-400万")

with row1_col3:
    st.subheader("📈 面积 vs 总价")
    fig3 = px.scatter(scatter_data, x='建筑面积', y='总价', color='所在区域',
                      title=None, 
                      color_discrete_sequence=['#c8946a','#dba87a','#b07d55','#f0c8a0','#8a6548','#e8b890','#a07050'],
                      render_mode='webgl')
    fig3.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font_color='#d0c4b8',
        height=160,
        margin=dict(l=10,r=10,t=10,b=10),
        yaxis_showgrid=False,
        xaxis_showgrid=False,
        # 图例右移：垂直排列，位于右侧
        legend=dict(
            orientation='v',
            x=1.02,
            y=1,
            xanchor='left',
            yanchor='top',
            font=dict(color='#d0c4b8', size=10),
            bgcolor='rgba(0,0,0,0)'
        )
    )
    fig3.update_xaxes(tickformat=".0f")
    fig3.update_yaxes(tickformat=".0f")
    st.plotly_chart(fig3, width='stretch', config={'displayModeBar': False})
    st.caption("面积与总价正相关，核心区域溢价更高")

st.divider()

# --- 第三行（3列，高度160px） ---
row2_col1, row2_col2, row2_col3 = st.columns(3)
with row2_col1:
    st.subheader("🏠 户型单价")
    plot_df4 = filtered_df.dropna(subset=['室'])
    if not plot_df4.empty:
        fig4 = px.box(plot_df4, x='室', y='单价', color='室', title=None,
                      color_discrete_sequence=['#c8946a','#dba87a','#b07d55','#f0c8a0','#8a6548'],
                      points=False)
        fig4.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                           font_color='#d0c4b8', height=160, margin=dict(l=10,r=10,t=10,b=10),
                           showlegend=False, yaxis_showgrid=False, xaxis_showgrid=False)
        fig4.update_yaxes(tickformat=".0f")
        st.plotly_chart(fig4, width='stretch', config={'displayModeBar': False})
        st.caption("1室单价最高（多为学区房），3-4室性价比优")
    else:
        st.info("无数据")

with row2_col2:
    st.subheader("⏳ 房屋年限")
    plot_df5 = filtered_df.dropna(subset=['房屋年限'])
    if not plot_df5.empty:
        fig5 = px.violin(plot_df5, x='房屋年限', y='单价', color='房屋年限', 
                         box=True, points=False, title=None,
                         color_discrete_sequence=['#c8946a','#dba87a','#b07d55'])
        fig5.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                           font_color='#d0c4b8', height=160, margin=dict(l=10,r=10,t=10,b=10),
                           showlegend=False, yaxis_showgrid=False, xaxis_showgrid=False)
        fig5.update_yaxes(tickformat=".0f")
        st.plotly_chart(fig5, width='stretch', config={'displayModeBar': False})
        st.caption("满五年房源溢价明显，未满两年价格偏低")
    else:
        st.info("无数据")

with row2_col3:
    st.subheader("🛠️ 装修影响")
    plot_df6 = filtered_df.dropna(subset=['装修情况'])
    if not plot_df6.empty:
        fig6 = px.box(plot_df6, x='装修情况', y='单价', color='装修情况', title=None,
                      color_discrete_sequence=['#c8946a','#dba87a','#b07d55','#f0c8a0'],
                      points=False)
        fig6.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                           font_color='#d0c4b8', height=160, margin=dict(l=10,r=10,t=10,b=10),
                           showlegend=False, yaxis_showgrid=False, xaxis_showgrid=False)
        fig6.update_yaxes(tickformat=".0f")
        st.plotly_chart(fig6, width='stretch', config={'displayModeBar': False})
        st.caption("精装溢价3000-5000元/㎡，毛坯价格最低")
    else:
        st.info("无数据")

st.divider()

# ============================================================
# 第四行：左列两个图表（占宽 3），右列地图（占宽 1）—— 地图更瘦
# ============================================================
col_left, col_right = st.columns([3, 1])  # 地图列只占约25%

with col_left:
    # 上半部分：各区域总价分布对比
    st.subheader("📦 各区域总价分布对比")
    fig_region_box = px.box(filtered_df, x='所在区域', y='总价', color='所在区域',
                            title=None, points=False,
                            color_discrete_sequence=['#c8946a','#dba87a','#b07d55','#f0c8a0','#8a6548','#e8b890','#a07050'])
    fig_region_box.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                                 font_color='#d0c4b8', height=230, margin=dict(l=10,r=10,t=10,b=10),
                                 showlegend=False, yaxis_showgrid=False, xaxis_showgrid=False)
    fig_region_box.update_yaxes(tickformat=".0f")
    st.plotly_chart(fig_region_box, width='stretch', config={'displayModeBar': False})
    st.caption("鼓楼/建邺总价区间明显更高，浦口/江宁分布较广")
    
    # 下半部分：区域单价中位数 vs 房源量
    st.subheader("📊 区域单价中位数 vs 房源量")
    region_stats = filtered_df.groupby('所在区域').agg(
        单价中位数=('单价', 'median'),
        房源数量=('id', 'count')
    ).reset_index().sort_values('单价中位数', ascending=False)
    
    fig_dual = go.Figure()
    fig_dual.add_trace(go.Bar(
        x=region_stats['所在区域'],
        y=region_stats['单价中位数'],
        name='单价中位数 (元/㎡)',
        marker_color='#c8946a',
        yaxis='y',
        text=region_stats['单价中位数'].round(0),
        textposition='outside',
        textfont_color='#d0c4b8'
    ))
    fig_dual.add_trace(go.Scatter(
        x=region_stats['所在区域'],
        y=region_stats['房源数量'],
        name='房源数量',
        marker_color='#f0c8a0',
        yaxis='y2',
        mode='lines+markers',
        line=dict(width=2, color='#f0c8a0')
    ))
    fig_dual.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font_color='#d0c4b8',
        height=230,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(showgrid=False, tickangle=0),
        yaxis=dict(
            showgrid=False,
            title='单价 (元/㎡)',
            title_font=dict(color='#c8946a'),
            tickfont=dict(color='#c8946a'),
            tickformat=".0f"
        ),
        yaxis2=dict(
            showgrid=False,
            overlaying='y',
            side='right',
            title='房源数',
            title_font=dict(color='#f0c8a0'),
            tickfont=dict(color='#f0c8a0'),
            tickformat=".0f"
        ),
        legend=dict(orientation='h', y=1.1, x=0.5, xanchor='center')
    )
    st.plotly_chart(fig_dual, width='stretch', config={'displayModeBar': False})
    st.caption("单价中位数高的区域房源量未必大，如鼓楼供应少，江宁/浦口量大价低")

with col_right:
    st.subheader("🗺️ 南京各区房价地图（填充色阶）")
    region_map = filtered_df.groupby('所在区域').agg(
        均价=('单价', 'mean'),
        房源数量=('id', 'count')
    ).reset_index()
    region_map['区域名'] = region_map['所在区域'] + '区'
    data_pairs = region_map[['区域名', '均价']].values.tolist()

    @st.cache_data
    def get_nanjing_geojson():
        import requests
        url = "https://geo.datav.aliyun.com/areas_v3/bound/320100_full.json"
        try:
            resp = requests.get(url, timeout=10)
            if resp.status_code == 200:
                return resp.json()
            else:
                return None
        except:
            return None

    geojson = get_nanjing_geojson()

    if geojson:
        from pyecharts.charts import Map
        from pyecharts import options as opts

        c = (
            Map(init_opts=opts.InitOpts(width="100%", height="410px", theme="dark", bg_color='rgba(0,0,0,0)'))
            .add(
                series_name="均价 (元/㎡)",
                data_pair=data_pairs,
                maptype="南京",
                is_map_symbol_show=False,
                zoom=1.2
            )
            .set_global_opts(
                title_opts=opts.TitleOpts(title="", pos_left="center"),
                visualmap_opts=opts.VisualMapOpts(
                    max_=int(region_map['均价'].max()) + 1000,
                    min_=int(region_map['均价'].min()) - 1000,
                    range_color=["#f5d0b0", "#e8b890", "#dba87a", "#c8946a", "#8a4a2a"],
                    orient="horizontal",
                    pos_left="center",
                    pos_top="bottom",
                    textstyle_opts=opts.TextStyleOpts(color="#d0c4b8", font_size=13)
                )
            )
            .set_series_opts(
                label_opts=opts.LabelOpts(
                    is_show=True,
                    formatter="{b}",
                    color="#f0d5b0",
                    font_size=14,
                    position="center"
                )
            )
        )

        option = c.dump_options()
        map_html = f"""
        <div id="map-container" style="width:100%; height:410px;"></div>
        <script src="https://cdn.jsdelivr.net/npm/echarts@5/dist/echarts.min.js"></script>
        <script>
            var dom = document.getElementById('map-container');
            var myChart = echarts.init(dom, 'dark');
            var option = {option};
            // 修改 visualMap 的 formatter，显示完整整数
            if (option.visualMap) {{
                var vm = Array.isArray(option.visualMap) ? option.visualMap[0] : option.visualMap;
                vm.formatter = function(value) {{
                    return Math.round(value);
                }};
            }}
            var geojson = {json.dumps(geojson)};
            echarts.registerMap('南京', geojson);
            myChart.setOption(option);
            window.addEventListener('resize', function() {{ myChart.resize(); }});
        </script>
        """
        st.components.v1.html(map_html, height=410)
        st.caption("颜色深浅 = 均价（元/㎡），区域越深房价越高；悬停查看具体数值")
    else:
        st.warning("⚠️ 无法加载南京 GeoJSON，请检查网络或使用本地文件")
        st.dataframe(region_map[['所在区域', '均价', '房源数量']].sort_values('均价', ascending=False))

st.divider()

# --- 第五行：重点区域对比（底部填充，高度180px） ---
col_sel, col_chart = st.columns([1.5, 3])
with col_sel:
    st.subheader("🎯 重点对比")
    available_regions = sorted(filtered_df['所在区域'].unique())
    default_compare = available_regions[:3] if len(available_regions) >= 3 else available_regions
    selected_compare = st.multiselect(
        "选择区域",
        options=available_regions,
        default=default_compare,
        key="compare_regions"
    )
with col_chart:
    if selected_compare:
        compare_df = filtered_df[filtered_df['所在区域'].isin(selected_compare)]
        region_compare = compare_df.groupby('所在区域').agg(
            均价=('单价', 'mean'),
            房源数=('id', 'count')
        ).reset_index().sort_values('均价', ascending=False)
        fig_compare = px.bar(
            region_compare, 
            x='所在区域', 
            y='均价',
            color='所在区域',
            color_discrete_sequence=['#c8946a','#dba87a','#b07d55','#f0c8a0','#8a6548','#e8b890','#a07050'],
            title=None,
            text='均价'
        )
        fig_compare.update_traces(texttemplate='%{text:.0f}', textposition='outside')
        fig_compare.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font_color='#d0c4b8',
            height=180,
            margin=dict(l=10, r=10, t=10, b=10),
            showlegend=False,
            yaxis_showgrid=False,
            xaxis_showgrid=False,
            xaxis=dict(tickangle=0)
        )
        fig_compare.update_yaxes(tickformat=".0f")
        st.plotly_chart(fig_compare, width='stretch', config={'displayModeBar': False})
        st.caption(f"房源数：{', '.join([f'{row[0]}: {row[1]}套' for row in region_compare[['所在区域','房源数']].values])}")
    else:
        st.info("请选择至少一个区域")
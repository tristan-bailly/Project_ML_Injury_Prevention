import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import xgboost as xgb

TEST_SEASON = 2025

st.set_page_config(page_title="Top 14 injury risk", layout="wide")
st.title("Top 14 - post-match injury risk")
st.caption(
    "Probability that the player's next appearance is a return from an absence of several club matches "
    "(v2b label). Computed after match t, using only public match-sheet data. "
    f"Model trained on seasons before {TEST_SEASON}/{str(TEST_SEASON + 1)[2:]}; only that season is shown."
)


@st.cache_data
def load_data():
    df = pd.read_csv("CSV/top14_ml_features_v2.csv", parse_dates=["match_date", "next_match_date"])
    groups = json.load(open("CSV/feature_groups_v2.json"))
    features = [f for g in groups.values() for f in g]
    for c in ["comp_level", "position"]:
        df[c] = df[c].astype("category")
    return df, features


@st.cache_resource
def train(_df, features):
    train_rows = _df[(_df.season < TEST_SEASON) & (_df.next_match_date < pd.Timestamp(TEST_SEASON, 7, 1))]
    model = xgb.XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
        min_child_weight=5, enable_categorical=True, tree_method="hist", random_state=42,
    )
    model.fit(train_rows[features], train_rows.y)
    return model


df, features = load_data()
model = train(df, features)

test = df[df.season == TEST_SEASON].copy()
test["risk"] = model.predict_proba(test[features])[:, 1]
base_rate = test.y.mean()
cut_5 = test.risk.quantile(0.95)
cut_20 = test.risk.quantile(0.80)


def tier(p):
    if p >= cut_5:
        return "Top 5%", "#ec4647"
    if p >= cut_20:
        return "Top 20%", "#f47230"
    return "Below top 20%", "#257de0"


view = st.sidebar.radio("View", ["Player", "Squad"])

if view == "Player":
    names = test.drop_duplicates("player_id").set_index("player_id").player_name.fillna("")
    labels = {pid: f"{n} ({pid})" if n else pid for pid, n in names.items()}
    pid = st.sidebar.selectbox("Player", sorted(labels, key=lambda k: labels[k]), format_func=labels.get)
    rows = test[test.player_id == pid].sort_values("match_date")
    date = st.sidebar.selectbox("Match", rows.match_date.dt.strftime("%Y-%m-%d").tolist()[::-1])
    row = rows[rows.match_date.dt.strftime("%Y-%m-%d") == date]
    p = float(row.risk.iloc[0])
    label, color = tier(p)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted risk", f"{p:.1%}")
    c2.metric("vs. season base rate", f"x{p / base_rate:.2f}")
    c3.metric("Rank in season", label)
    c4.metric("Matches since last return",
              "-" if pd.isna(row.matches_since_return.iloc[0]) else int(row.matches_since_return.iloc[0]))

    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=rows.match_date, y=rows.risk, mode="lines+markers",
                                 line=dict(color="#257de0", width=2), name="Predicted risk"))
        fig.add_hline(y=base_rate, line=dict(color="#9a9a9a", dash="dash"),
                      annotation_text="season base rate", annotation_position="top left")
        fig.add_trace(go.Scatter(x=row.match_date, y=row.risk, mode="markers",
                                 marker=dict(color=color, size=12), name="Selected match"))
        fig.update_layout(height=360, yaxis_tickformat=".0%", showlegend=False,
                          title="Risk over the season", margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig, use_container_width=True)

    with right:
        contrib = model.get_booster().predict(
            xgb.DMatrix(row[features], enable_categorical=True), pred_contribs=True
        )[0][:-1]
        imp = pd.DataFrame({"feature": features, "value": row[features].iloc[0].values, "contribution": contrib})
        imp = imp.reindex(imp.contribution.abs().sort_values(ascending=False).index).head(8)
        fig = go.Figure(go.Bar(
            x=imp.contribution, y=imp.feature, orientation="h",
            marker_color=np.where(imp.contribution > 0, "#ec4647", "#257de0"),
            text=[f"{v:.2f}" if isinstance(v, (float, np.floating)) else str(v) for v in imp.value],
            textposition="outside",
        ))
        fig.update_layout(height=360, yaxis=dict(autorange="reversed"), title="Main SHAP contributions (log-odds)",
                          margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig, use_container_width=True)

else:
    clubs = sorted(test.club.dropna().unique())
    club = st.sidebar.selectbox("Club", clubs)
    dates = test[test.club == club].match_date.dt.strftime("%Y-%m-%d").drop_duplicates().sort_values().tolist()
    date = st.sidebar.selectbox("Match", dates[::-1])
    squad = test[(test.club == club) & (test.match_date.dt.strftime("%Y-%m-%d") == date)].sort_values("risk", ascending=False)
    squad = squad.assign(tier=squad.risk.map(lambda p: tier(p)[0]), lift=squad.risk / base_rate)
    st.subheader(f"{club} - {date}")
    st.dataframe(
        squad[["player_name", "position", "risk", "lift", "tier", "matches_since_return", "season_minutes"]]
        .rename(columns={"player_name": "Player", "position": "Position", "risk": "Risk", "lift": "x base rate",
                         "tier": "Rank in season", "matches_since_return": "Matches since return",
                         "season_minutes": "Season minutes"})
        .style.format({"Risk": "{:.1%}", "x base rate": "{:.2f}", "Season minutes": "{:.0f}"}),
        use_container_width=True, hide_index=True,
    )

st.sidebar.markdown("---")
st.sidebar.caption(
    f"Season base rate: {base_rate:.1%}. In evaluation, the top 5% of player-matches had a precision of "
    "about 25% (lift 2.5). Use as a watch-list, not as an individual diagnosis."
)

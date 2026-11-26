import streamlit as st
import pandas as pd
import numpy as np
from model import NFLValueModel, GAME_FEATURES, PROP_FEATURES, edge_report, normal_over_probability

st.set_page_config(page_title="NFL Value Predictor", page_icon="🏈", layout="wide")
st.title("🏈 NFL Value Predictor")
st.caption("Research and decision-support dashboard · predictions are estimates, not guarantees")

if "model" not in st.session_state:
    st.session_state.model = NFLValueModel()
if "game_metrics" not in st.session_state:
    st.session_state.game_metrics = None

with st.sidebar:
    st.header("Model data")
    games_file = st.file_uploader("Historical games CSV", type="csv", key="games")
    props_file = st.file_uploader("Historical player stats CSV (optional)", type="csv", key="props")
    st.caption("Use only pre-game features for training. Keep seasons chronological.")

tab1, tab2, tab3, tab4 = st.tabs(["Train & validate", "Game matchup", "Player props", "Data templates"])

with tab1:
    st.subheader("Train and evaluate")
    if games_file:
        games = pd.read_csv(games_file)
        st.write(f"Loaded {len(games):,} game rows")
        st.dataframe(games.head(8), use_container_width=True)
        if st.button("Train game models", type="primary"):
            try:
                metrics = st.session_state.model.train_games(games)
                st.session_state.game_metrics = metrics
                st.success("Models trained using a chronological 80/20 split.")
            except Exception as e:
                st.error(str(e))
    if st.session_state.game_metrics:
        m = st.session_state.game_metrics
        cols = st.columns(5)
        cols[0].metric("Holdout games", m["test_games"])
        cols[1].metric("Winner accuracy", f'{m["accuracy"]:.1%}')
        cols[2].metric("Brier score", f'{m["brier"]:.3f}', help="Lower is better; 0 is perfect.")
        cols[3].metric("Margin MAE", f'{m["margin_mae"]:.1f} pts')
        cols[4].metric("Total MAE", f'{m["total_mae"]:.1f} pts')
        st.info("These are historical holdout results, not a promise of future performance. Refit and validate by season before relying on the model.")
    if props_file:
        props = pd.read_csv(props_file)
        st.write(f"Loaded {len(props):,} player-game rows")
        if st.button("Train player prop model"):
            try:
                n = st.session_state.model.train_props(props)
                st.success(f"Player prop model trained on {n} rows.")
            except Exception as e:
                st.error(str(e))

with tab2:
    st.subheader("Predict a matchup")
    if not st.session_state.model.game_trained:
        st.warning("Upload historical games and train the model first.")
    c1, c2 = st.columns(2)
    with c1:
        home = st.text_input("Home team", "Home team")
    with c2:
        away = st.text_input("Away team", "Away team")
    defaults = {
        "elo_diff": 0, "offense_epa_diff": 0, "defense_epa_diff": 0,
        "qb_rating_diff": 0, "turnover_diff": 0, "injury_impact_diff": 0,
        "home_advantage": 1, "recent_form_diff": 0, "rest_days_diff": 0,
        "weather_impact": 0
    }
    with st.form("matchup"):
        st.caption("Enter HOME minus AWAY differences. For defense EPA, use a consistent convention where positive means the home defense is better.")
        vals = {}
        cols = st.columns(2)
        for i, f in enumerate(GAME_FEATURES):
            with cols[i % 2]:
                vals[f] = st.number_input(f.replace("_", " ").title(), value=float(defaults[f]), step=0.1)
        submitted = st.form_submit_button("Run prediction", type="primary")
    if submitted and st.session_state.model.game_trained:
        try:
            r = st.session_state.model.predict_game(vals)
            p = r["home_win_probability"]
            st.divider()
            a, b, c = st.columns(3)
            a.metric(f"{home} win probability", f"{p:.1%}")
            b.metric(f"{away} win probability", f"{1-p:.1%}")
            c.metric("Projected score", f'{home} {r["home_score"]:.1f} – {away} {r["away_score"]:.1f}')
            st.metric("Projected home margin", f'{r["home_margin"]:+.1f} points')
            st.metric("Projected game total", f'{r["total_points"]:.1f} points')
            st.caption("Score projections are derived from the independently modeled margin and total; they are not exact-score probabilities.")
        except Exception as e:
            st.error(str(e))

with tab3:
    st.subheader("Player prop value")
    if not st.session_state.model.prop_trained:
        st.warning("Optional: train a player model in the first tab using historical player-game rows.")
    with st.form("prop"):
        player = st.text_input("Player", "Player name")
        stat = st.selectbox("Market", ["Passing yards", "Rushing yards", "Receiving yards", "Receptions", "Passing TDs", "Any other numeric stat"])
        a, b, c = st.columns(3)
        player_avg = a.number_input("Player season average", min_value=0.0, value=65.0)
        opponent_allowance = b.number_input("Opponent allowance", min_value=0.0, value=65.0)
        projected_opportunity = c.number_input("Projected opportunity (attempts/targets/carries)", min_value=0.0, value=20.0)
        d, e, f = st.columns(3)
        recent_avg = d.number_input("Recent average", min_value=0.0, value=65.0)
        season_games = e.number_input("Games played", min_value=1, value=10)
        home_game = f.selectbox("Venue", ["Home", "Away"]) == "Home"
        line = st.number_input("Prop line", min_value=0.0, value=64.5)
        over_odds = st.number_input("Over American odds", value=-110)
        under_odds = st.number_input("Under American odds", value=-110)
        prop_submit = st.form_submit_button("Evaluate prop")
    if prop_submit:
        if not st.session_state.model.prop_trained:
            st.error("Train the player prop model first.")
        else:
            try:
                mean = st.session_state.model.predict_prop({
                    "player_avg": player_avg, "opponent_allowance": opponent_allowance,
                    "projected_opportunity": projected_opportunity, "recent_avg": recent_avg,
                    "season_games": season_games, "home_game": int(home_game)
                })
                # SD is an approximation; calibrate by market/stat from real residuals for production.
                sd = max(3.0, mean * .22)
                over_p = normal_over_probability(mean, line, sd)
                under_p = 1 - over_p
                over = edge_report(over_p, over_odds)
                under = edge_report(under_p, under_odds)
                st.metric(f"{player} projected {stat.lower()}", f"{mean:.1f}")
                st.write(f"Estimated Over probability: **{over_p:.1%}** · Under: **{under_p:.1%}**")
                st.write(pd.DataFrame([
                    {"Side":"Over", **over}, {"Side":"Under", **under}
                ]).style.format({"market_implied":"{:.1%}","model_probability":"{:.1%}","edge":"{:+.1%}","ev_per_unit":"{:+.3f}"}))
                st.caption("Prop probabilities use a provisional normal approximation and estimated standard deviation. Calibrate per-stat residuals and account for push rules before production use.")
            except Exception as e:
                st.error(str(e))

with tab4:
    st.subheader("CSV schemas")
    st.markdown("**Historical games CSV** — one row per game, sorted internally by game_date.")
    st.code(",".join(["game_date","home_team","away_team"] + GAME_FEATURES + ["home_win","home_margin","total_points"]), language="text")
    st.markdown("**Historical player stats CSV** — one row per player per game.")
    st.code(",".join(["player","game_date"] + PROP_FEATURES + ["actual_stat"]), language="text")
    st.markdown("""
**Feature conventions**
- `home_win`: 1 if home team won, else 0.
- `home_margin`: home score minus away score.
- `total_points`: home score plus away score.
- Every `*_diff` field is home minus away; define each metric consistently.
- `defense_epa_diff`: encode so positive means the home defense is stronger.
- `injury_impact_diff`: estimated available-player impact, home minus away.
- `weather_impact`: numeric pregame adjustment, with direction documented in your data dictionary.
- `opponent_allowance`: opponent's allowed production for that stat.
- `projected_opportunity`: expected attempts, carries, or targets, appropriate to the stat.
""")

# NFL Value Predictor

A local Streamlit dashboard and Python modeling starter for NFL game and player-prop research.

## Included
- Home/away win probability (logistic regression)
- Home margin and game total projections (Ridge regression)
- Player-stat projection (Ridge regression)
- American-odds conversion, implied probability, edge and expected value
- Chronological 80/20 holdout evaluation
- CSV-driven workflow; manual matchup predictions on demand

## Run locally
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Open the local URL printed by Streamlit (normally http://localhost:8501).

## Data requirements
See the Data templates tab in the app. Historical game rows must include:
`game_date`, all features in `GAME_FEATURES`, `home_win`, `home_margin`, `total_points`.

Player rows must include:
`player_avg`, `opponent_allowance`, `projected_opportunity`, `recent_avg`,
`season_games`, `home_game`, `actual_stat`.

Use pregame snapshots only. Never include closing or postgame information in features if the model is intended to make earlier predictions. Avoid random train/test splits; the included split is chronological.

## Important limitations
This is a starter framework, not a pre-trained or live-data model. It does not ship with proprietary stats, odds, injury feeds, or sportsbook integrations. Predictions are only as good as the data and feature definitions. The player prop uncertainty calculation is provisional and must be calibrated by stat type using out-of-sample residuals. Add walk-forward testing, probability calibration, line-shopping, push handling, and market-specific validation before using real money.

## Suggested production upgrades
1. Build a repeatable data ingestion pipeline from licensed/reliable data providers.
2. Store timestamped odds snapshots and injury reports so historical backtests avoid look-ahead bias.
3. Train/calibrate separate models by market and stat type.
4. Compare against consensus market probabilities after removing vig.
5. Track closing-line value, ROI, yield, drawdown, calibration, and sample size.
6. Add automated weekly refresh and a scheduled prediction report.

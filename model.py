from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, brier_score_loss, mean_absolute_error
from sklearn.calibration import CalibratedClassifierCV

GAME_FEATURES = [
    "elo_diff", "offense_epa_diff", "defense_epa_diff", "qb_rating_diff",
    "turnover_diff", "injury_impact_diff", "home_advantage",
    "recent_form_diff", "rest_days_diff", "weather_impact"
]
PROP_FEATURES = ["player_avg", "opponent_allowance", "projected_opportunity",
                 "recent_avg", "season_games", "home_game"]

def _numeric_frame(df, cols):
    x = df.reindex(columns=cols).copy()
    for c in cols:
        x[c] = pd.to_numeric(x[c], errors="coerce")
    return x.replace([np.inf, -np.inf], np.nan)

class NFLValueModel:
    """Pre-game model. Input rows must contain only information available before kickoff."""
    def __init__(self):
        self.win_model = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(C=0.5, max_iter=3000))
        ])
        self.margin_model = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=15.0))
        ])
        self.total_model = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=20.0))
        ])
        self.prop_model = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=10.0))
        ])
        self.game_trained = False
        self.prop_trained = False

    def train_games(self, games):
        required = set(GAME_FEATURES + ["home_win", "home_margin", "total_points", "game_date"])
        missing = required - set(games.columns)
        if missing:
            raise ValueError("Games CSV missing columns: " + ", ".join(sorted(missing)))
        g = games.copy()
        g["game_date"] = pd.to_datetime(g["game_date"], errors="coerce")
        g = g.dropna(subset=["game_date", "home_win", "home_margin", "total_points"])
        g = g.sort_values("game_date").reset_index(drop=True)
        if len(g) < 40:
            raise ValueError("Use at least 40 historical games; 200+ is strongly preferred.")
        cut = max(int(len(g) * .8), 1)
        tr, te = g.iloc[:cut], g.iloc[cut:]
        if len(te) == 0:
            raise ValueError("Not enough games for a chronological holdout.")
        Xtr, Xte = _numeric_frame(tr, GAME_FEATURES), _numeric_frame(te, GAME_FEATURES)
        ytr = pd.to_numeric(tr["home_win"], errors="coerce").astype(int)
        if ytr.nunique() < 2:
            raise ValueError("Training data must contain both home wins and away wins.")
        self.win_model.fit(Xtr, ytr)
        self.margin_model.fit(Xtr, pd.to_numeric(tr["home_margin"]))
        self.total_model.fit(Xtr, pd.to_numeric(tr["total_points"]))
        p = self.win_model.predict_proba(Xte)[:, 1]
        pred_margin = self.margin_model.predict(Xte)
        pred_total = self.total_model.predict(Xte)
        self.game_trained = True
        return {
            "train_games": len(tr), "test_games": len(te),
            "accuracy": accuracy_score(pd.to_numeric(te["home_win"]).astype(int), (p >= .5).astype(int)),
            "brier": brier_score_loss(pd.to_numeric(te["home_win"]).astype(int), p),
            "margin_mae": mean_absolute_error(pd.to_numeric(te["home_margin"]), pred_margin),
            "total_mae": mean_absolute_error(pd.to_numeric(te["total_points"]), pred_total)
        }

    def predict_game(self, row):
        if not self.game_trained:
            raise RuntimeError("Train the game model first.")
        x = _numeric_frame(pd.DataFrame([row]), GAME_FEATURES)
        home_p = float(self.win_model.predict_proba(x)[0, 1])
        margin = float(self.margin_model.predict(x)[0])
        total = max(20.0, float(self.total_model.predict(x)[0]))
        # Approximate score split consistent with predicted margin and total.
        home_score = max(0, (total + margin) / 2)
        away_score = max(0, (total - margin) / 2)
        return {"home_win_probability": home_p, "away_win_probability": 1-home_p,
                "home_margin": margin, "total_points": total,
                "home_score": home_score, "away_score": away_score}

    def train_props(self, props):
        required = set(PROP_FEATURES + ["actual_stat"])
        missing = required - set(props.columns)
        if missing:
            raise ValueError("Props CSV missing columns: " + ", ".join(sorted(missing)))
        p = props.dropna(subset=["actual_stat"]).copy()
        if len(p) < 30:
            raise ValueError("Use at least 30 historical player-game rows; 100+ preferred.")
        X = _numeric_frame(p, PROP_FEATURES)
        y = pd.to_numeric(p["actual_stat"], errors="coerce")
        self.prop_model.fit(X, y)
        self.prop_trained = True
        return len(p)

    def predict_prop(self, row):
        if not self.prop_trained:
            raise RuntimeError("Upload historical player props and train the props model first.")
        x = _numeric_frame(pd.DataFrame([row]), PROP_FEATURES)
        return max(0.0, float(self.prop_model.predict(x)[0]))

def american_to_decimal(odds):
    odds = float(odds)
    return 1 + (odds/100 if odds > 0 else 100/abs(odds))

def implied_probability(american_odds):
    o = float(american_odds)
    return 100/(o+100) if o > 0 else abs(o)/(abs(o)+100)

def expected_value_per_unit(model_prob, american_odds):
    # Net profit for a 1-unit stake, excluding pushes.
    dec = american_to_decimal(american_odds)
    return model_prob * (dec - 1) - (1 - model_prob)

def edge_report(model_prob, american_odds, min_edge=0.03):
    market = implied_probability(american_odds)
    edge = model_prob - market
    return {"market_implied": market, "model_probability": model_prob,
            "edge": edge, "ev_per_unit": expected_value_per_unit(model_prob, american_odds),
            "qualifies": edge >= min_edge}

def normal_over_probability(mean, line, sd):
    from math import erf, sqrt
    z = (float(line) - float(mean)) / max(float(sd), 0.01)
    cdf = .5 * (1 + erf(z / sqrt(2)))
    return 1 - cdf

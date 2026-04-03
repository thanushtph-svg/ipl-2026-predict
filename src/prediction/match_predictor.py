"""
Single match predictor and 2026 schedule runner.

Usage:
  from src.prediction.match_predictor import predict_match
  result = predict_match("MI", "CSK")

  from src.prediction.match_predictor import predict_schedule_from_csv
  df = predict_schedule_from_csv()
"""
import os
import sys
from datetime import datetime
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config import BASE_DIR, PROCESSED_MATCHES_CSV, RESULTS_DIR, TEAMS, TEAM_ALIASES
from src.prediction.predict_2026 import build_matchup_features


TEAM_NAME_TO_ID = {name: team_id for team_id, name in TEAMS.items()}

VENUE_ALIASES = {
    "ACA Stadium": "Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium",
    "Bharat Ratna Shri Atal Bihari Vajpayee Ekana Crick": "BRSABV Ekana Cricket Stadium",
    "Rajiv Gandhi International Stadium": "Rajiv Gandhi International Cricket Stadium",
}


def normalize_team_name(team_name: str) -> str:
    if not isinstance(team_name, str):
        return team_name
    team_name = team_name.strip()
    if team_name in TEAMS:
        return team_name
    if team_name in TEAM_ALIASES:
        return TEAM_ALIASES[team_name]
    return TEAM_NAME_TO_ID.get(team_name, team_name)


def normalize_venue_name(venue: str) -> str:
    if pd.isna(venue):
        return ""
    venue = str(venue).strip()
    return VENUE_ALIASES.get(venue, venue)


def _extract_actual_result(raw_result) -> str | None:
    """Return normalized winner team id if Result is present, else None."""
    if pd.isna(raw_result):
        return None
    result = str(raw_result).strip()
    if not result:
        return None
    return normalize_team_name(result)


def _load_prediction_model():
    from src.models.ensemble_model import EnsembleModel

    try:
        model = EnsembleModel()
        model.load()
        return model
    except FileNotFoundError:
        from src.models.xgboost_model import XGBoostModel

        model = XGBoostModel()
        model.load()
        return model


def predict_match(team1: str, team2: str, venue: str = None,
                  toss_winner: str = None, toss_decision: str = "field") -> dict:
    """
    Predict the winner of a single match.

    Args:
        team1: Team abbreviation (e.g. 'MI')
        team2: Team abbreviation (e.g. 'CSK')
        venue: Optional venue name (defaults to neutral venue)
        toss_winner: Optional toss winner (defaults to team1)
        toss_decision: 'bat' or 'field' (default: 'field')

    Returns:
        dict with team1_win_prob, team2_win_prob, predicted_winner
    """
    model = _load_prediction_model()

    matches_df = pd.read_csv(PROCESSED_MATCHES_CSV)
    venues = [venue] if venue else None

    feats = build_matchup_features(team1, team2, matches_df, venues=venues)

    if toss_winner is not None:
        feats["toss_won_by_team1"] = int(toss_winner == team1)
    else:
        feats["toss_won_by_team1"] = 1

    feats["toss_decision_bat"] = int(toss_decision == "bat")

    probs = model.predict_proba(feats)
    t1_prob = probs[:, 1].mean()
    t2_prob = 1 - t1_prob

    winner = team1 if t1_prob >= 0.5 else team2

    return {
        "team1": team1,
        "team1_name": TEAMS.get(team1, team1),
        "team1_win_prob": round(t1_prob * 100, 2),
        "team2": team2,
        "team2_name": TEAMS.get(team2, team2),
        "team2_win_prob": round(t2_prob * 100, 2),
        "predicted_winner": winner,
        "predicted_winner_name": TEAMS.get(winner, winner),
        "confidence": round(max(t1_prob, t2_prob) * 100, 2),
    }


def predict_schedule_from_csv(schedule_csv: str | None = None,
                              output_csv: str | None = None) -> pd.DataFrame:
    """Predict winners for every fixture in the 2026 schedule CSV."""
    schedule_path = schedule_csv or os.path.join(BASE_DIR, "ipl-2026-UTC.csv")
    output_path = output_csv or os.path.join(RESULTS_DIR, "ipl_2026_match_predictions.csv")

    schedule_df = pd.read_csv(schedule_path)
    matches_df = pd.read_csv(PROCESSED_MATCHES_CSV)
    model = _load_prediction_model()

    rows = []
    for _, fixture in schedule_df.iterrows():
        home_team = normalize_team_name(str(fixture["Home Team"]))
        away_team = normalize_team_name(str(fixture["Away Team"]))
        venue = normalize_venue_name(str(fixture["Location"]))
        actual_winner = _extract_actual_result(fixture.get("Result"))

        feats = build_matchup_features(home_team, away_team, matches_df, venues=[venue] if venue else None)
        probs = model.predict_proba(feats)
        home_win_prob = float(probs[:, 1].mean())
        away_win_prob = 1.0 - home_win_prob
        model_winner = home_team if home_win_prob >= away_win_prob else away_team

        if actual_winner:
            winner = actual_winner
            source = "actual"
        else:
            winner = model_winner
            source = "model"

        rows.append({
            "match_number": int(fixture["Match Number"]),
            "round_number": int(fixture["Round Number"]),
            "date": fixture["Date"],
            "location": fixture["Location"],
            "venue": venue,
            "home_team": home_team,
            "away_team": away_team,
            "home_team_name": TEAMS.get(home_team, home_team),
            "away_team_name": TEAMS.get(away_team, away_team),
            "predicted_winner": winner,
            "predicted_winner_name": TEAMS.get(winner, winner),
            "model_predicted_winner": model_winner,
            "model_predicted_winner_name": TEAMS.get(model_winner, model_winner),
            "actual_winner": actual_winner or "",
            "home_win_prob": round(home_win_prob * 100, 2),
            "away_win_prob": round(away_win_prob * 100, 2),
            "confidence": round(max(home_win_prob, away_win_prob) * 100, 2),
            "outcome_source": source,
        })

    result_df = pd.DataFrame(rows)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    saved_path = output_path
    try:
        result_df.to_csv(output_path, index=False)
    except PermissionError:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        root, ext = os.path.splitext(output_path)
        saved_path = f"{root}_{stamp}{ext}"
        result_df.to_csv(saved_path, index=False)
        print(
            "Default output file is locked. "
            f"Saved fixture predictions to fallback path: {saved_path}"
        )
    else:
        print(f"Fixture predictions saved: {saved_path}")
    return result_df


def print_match_result(result: dict):
    print("\n" + "─"*50)
    print("  MATCH PREDICTION")
    print("─"*50)
    print(f"  {result['team1_name']:<30} {result['team1_win_prob']:>6.2f}%")
    print(f"  {result['team2_name']:<30} {result['team2_win_prob']:>6.2f}%")
    print("─"*50)
    print(f"  Winner: {result['predicted_winner_name']}  ({result['confidence']:.2f}% confidence)")
    print("─"*50)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "schedule":
        predict_schedule_from_csv()
    else:
        t1 = sys.argv[1] if len(sys.argv) > 1 else "MI"
        t2 = sys.argv[2] if len(sys.argv) > 2 else "CSK"
        result = predict_match(t1, t2)
        print_match_result(result)

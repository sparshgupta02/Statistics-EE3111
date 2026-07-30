import pandas as pd
import numpy as np


MIN_BALLS_3 = 18
MIN_BALLS_6 = 36


def r2_score(y_true, y_pred):
	"""Compute R2 score without sklearn."""
	y_true = np.asarray(y_true)
	y_pred = np.asarray(y_pred)
	ss_res = np.sum((y_true - y_pred) ** 2)
	ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
	if ss_tot == 0:
		return 0.0
	return 1 - (ss_res / ss_tot)


def load_powerplay_summary(csv_path):
	required_cols = {
		"match_id",
		"batting_team",
		"innings",
		"ball",
		"runs_off_bat",
		"extras",
		"wicket_type",
	}

	df = pd.read_csv(csv_path, low_memory=False)
	missing = sorted(required_cols - set(df.columns))
	if missing:
		raise ValueError(f"Missing required columns: {missing}")

	df = df[df["innings"] == 1].copy()

	df["ball"] = pd.to_numeric(df["ball"], errors="coerce")
	df = df[df["ball"].notna()].copy()
	df["over"] = df["ball"].astype(int)

	df["runs_off_bat"] = pd.to_numeric(df["runs_off_bat"], errors="coerce").fillna(0)
	df["extras"] = pd.to_numeric(df["extras"], errors="coerce").fillna(0)
	df["total_runs"] = df["runs_off_bat"] + df["extras"]

	wicket_type = df["wicket_type"].fillna("").astype(str).str.strip()
	df["is_wicket"] = (wicket_type != "") & (wicket_type.str.lower() != "nan")

	df["is_over_3"] = df["over"] < 3
	df["is_over_6"] = df["over"] < 6

	group_cols = ["match_id", "batting_team"]

	runs_6 = df[df["is_over_6"]].groupby(group_cols)["total_runs"].sum()
	wickets_3 = df[df["is_over_3"]].groupby(group_cols)["is_wicket"].sum()
	balls_3 = df[df["is_over_3"]].groupby(group_cols)["ball"].count()
	balls_6 = df[df["is_over_6"]].groupby(group_cols)["ball"].count()

	summary = pd.concat([runs_6, wickets_3, balls_3, balls_6], axis=1)
	summary.columns = ["runs_6", "wickets_3", "balls_3", "balls_6"]
	summary = summary.dropna()
	summary = summary[
		(summary["balls_3"] >= MIN_BALLS_3) & (summary["balls_6"] >= MIN_BALLS_6)
	]

	summary["wickets_3"] = summary["wickets_3"].astype(int)
	return summary.reset_index()


def fit_polynomial_models(data, degrees=(1, 2, 3)):
	x = data["wickets_3"].to_numpy(dtype=float)
	y = data["runs_6"].to_numpy(dtype=float)

	results = []
	for degree in degrees:
		coeffs = np.polyfit(x, y, degree)
		poly = np.poly1d(coeffs)
		y_pred = poly(x)
		rmse = np.sqrt(np.mean((y - y_pred) ** 2))
		r2 = r2_score(y, y_pred)
		results.append({
			"degree": degree,
			"coeffs": coeffs,
			"poly": poly,
			"rmse": rmse,
			"r2": r2,
		})

	results.sort(key=lambda r: (r["r2"], -r["rmse"]), reverse=True)
	return results


def main():
	csv_path = "ipl_combined_cleaned.csv"
	summary = load_powerplay_summary(csv_path)

	print("Loaded innings:", len(summary))
	print("Wickets at 3 overs (min/max):", summary["wickets_3"].min(), summary["wickets_3"].max())
	print("Runs at 6 overs (min/max):", summary["runs_6"].min(), summary["runs_6"].max())

	results = fit_polynomial_models(summary, degrees=(1, 2, 3))

	print("\nModel fit comparison (runs_6 vs wickets_3):")
	print(f"{'degree':<8}{'r2':>10}{'rmse':>12}")
	for item in results:
		print(f"{item['degree']:<8}{item['r2']:>10.4f}{item['rmse']:>12.4f}")

	best = results[0]
	print("\nBest fit by R2:")
	print(f"  degree: {best['degree']}")
	print(f"  r2:     {best['r2']:.4f}")
	print(f"  rmse:   {best['rmse']:.4f}")
	print("  equation:")
	print(best["poly"])


if __name__ == "__main__":
	main()

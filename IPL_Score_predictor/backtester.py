import pandas as pd
import numpy as np
from io import StringIO
from main import predict
import warnings
warnings.filterwarnings('ignore')

def get_actual_6_over_score(match_balls):
    """
    Calculate actual runs scored in first 6 overs.
    Counts all deliveries in overs 0-5 (including extra deliveries from wides/noballs).
    
    Parameters:
    - match_balls: list of ball dictionaries
    
    Returns:
    - int: Total runs in first 6 overs
    """
    runs = 0
    
    for ball in match_balls:
        try:
            # Ball format: over.ball_number (e.g., 0.1, 1.5, 2.7, 5.7, etc.)
            ball_str = str(ball['ball'])
            parts = ball_str.split('.')
            over = int(parts[0])
            
            # Only count first 6 overs (0-5)
            # This includes extra deliveries (7+) from wides/noballs in these overs
            if over >= 6:
                break
            
            # Count runs from bat
            ball_runs = int(ball['runs_off_bat']) if pd.notna(ball['runs_off_bat']) else 0
            runs += ball_runs
            
            # Count extras only once (extras column already includes wides+noballs+byes+legbyes)
            extras = int(ball['extras']) if pd.notna(ball['extras']) else 0
            runs += extras
            
        except (ValueError, KeyError, TypeError):
            continue
    
    return runs


def get_actual_3_over_score(match_balls):
    """
    Calculate actual runs scored in first 3 overs.
    Counts all deliveries in overs 0-2 (including extra deliveries from wides/noballs).
    """
    runs = 0

    for ball in match_balls:
        try:
            ball_str = str(ball['ball'])
            parts = ball_str.split('.')
            over = int(parts[0])

            if over >= 3:
                break

            ball_runs = int(ball['runs_off_bat']) if pd.notna(ball['runs_off_bat']) else 0
            runs += ball_runs

            extras = int(ball['extras']) if pd.notna(ball['extras']) else 0
            runs += extras

        except (ValueError, KeyError, TypeError):
            continue

    return runs


def get_actual_6_over_score_debug(match_balls, match_id):
    """
    Calculate actual runs scored in first 6 overs with detailed breakdown.
    Includes all deliveries in overs 0-5 (including extras from wides/noballs).
    """
    runs = 0
    over_runs = {}
    
    for ball in match_balls:
        try:
            ball_str = str(ball['ball'])
            parts = ball_str.split('.')
            over = int(parts[0])
            
            if over >= 6:
                break
            
            if over not in over_runs:
                over_runs[over] = 0
            
            # Count runs from ball
            ball_runs = int(ball['runs_off_bat']) if pd.notna(ball['runs_off_bat']) else 0
            runs += ball_runs
            over_runs[over] += ball_runs
            
            # Count extras only (not wides/noballs/etc. separately)
            extras = int(ball['extras']) if pd.notna(ball['extras']) else 0
            runs += extras
            over_runs[over] += extras
            
        except (ValueError, KeyError, TypeError):
            continue
    
    # Print breakdown
    print(f"\n=== Match {match_id} Breakdown ===")
    for over in sorted(over_runs.keys()):
        print(f"  Over {over}: {over_runs[over]} runs")
    print(f"  Total: {runs} runs")
    
    return runs


def get_first_3_overs_csv(match_balls):
    """
    Extract ball-by-ball data for first 3 overs and return as CSV string.
    
    Parameters:
    - match_balls: DataFrame of ball-by-ball data
    
    Returns:
    - str: CSV format of first 3 overs data
    """
    # Convert to DataFrame if it's a list
    if isinstance(match_balls, list):
        df = pd.DataFrame(match_balls)
    else:
        df = match_balls.copy()
    
    # Filter for first 18 balls (3 overs: 0, 1, 2)
    df['ball_over'] = df['ball'].astype(float).apply(lambda x: int(x))
    df_3_overs = df[df['ball_over'] < 3].copy()
    
    # Convert back to CSV string
    return df_3_overs.to_csv(index=False)


def backtest_on_dataset(csv_file_path, max_matches=None):
    """
    Run backtester on entire dataset.
    
    Parameters:
    - csv_file_path: path to the CSV file with ball-by-ball data
    - max_matches: maximum number of matches to test (None for all)
    
    Returns:
    - dict: Statistics including RMSE for model and baseline
    """
    
    print("Loading dataset...")
    df = pd.read_csv(csv_file_path)
    
    # Get unique matches
    unique_matches = df['match_id'].unique()
    if max_matches:
        unique_matches = unique_matches[:max_matches]
    
    print(f"Total matches in dataset: {len(unique_matches)}")
    if max_matches:
        print(f"Testing on: {max_matches} matches")
    
    model_predictions = []
    baseline_predictions = []
    actuals = []
    model_errors = []
    baseline_errors = []
    comparison_rows = []
    failed_predictions = 0
    successful_predictions = 0
    
    print("\nRunning predictions...")
    print("-" * 80)
    
    for idx, match_id in enumerate(unique_matches):
        try:
            # Get all balls for this match, first innings only
            match_data = df[(df['match_id'] == match_id) & (df['innings'] == 1)]
            
            if len(match_data) < 18:
                # Not enough data for first 3 overs
                failed_predictions += 1
                continue
            
            # Sort by ball number to ensure correct order
            match_data = match_data.sort_values('ball').reset_index(drop=True)
            
            # Convert to list of dictionaries for easier processing
            match_balls = match_data.to_dict('records')
            
            # Get actual 6 over score
            actual_score = get_actual_6_over_score(match_balls)

            # Baseline prediction: 2.2x runs in first 3 overs
            runs_3 = get_actual_3_over_score(match_balls)
            baseline_prediction = runs_3 * 2.2

            # Model prediction
            first_3_overs_csv = get_first_3_overs_csv(match_data)
            model_prediction = predict(f"Match {match_id}", first_3_overs_csv)

            if model_prediction is None:
                failed_predictions += 1
                continue
            
            # Store results
            model_predictions.append(model_prediction)
            baseline_predictions.append(baseline_prediction)
            actuals.append(actual_score)
            model_errors.append(abs(model_prediction - actual_score))
            baseline_errors.append(abs(baseline_prediction - actual_score))
            comparison_rows.append({
                "match_id": match_id,
                "actual_6_over": actual_score,
                "runs_3_over": runs_3,
                "model_prediction": float(model_prediction),
                "baseline_prediction": float(baseline_prediction),
                "model_error": float(model_errors[-1]),
                "baseline_error": float(baseline_errors[-1]),
            })
            successful_predictions += 1
            
            # Print progress every 10 matches
            if (idx + 1) % 10 == 0:
                rmse_model_so_far = calculate_rmse(model_predictions, actuals)
                rmse_baseline_so_far = calculate_rmse(baseline_predictions, actuals)
                print(
                    f"Processed {idx + 1}/{len(unique_matches)} matches - "
                    f"RMSE model: {rmse_model_so_far:.4f}, baseline(2.2x): {rmse_baseline_so_far:.4f}"
                )
        
        except Exception as e:
            failed_predictions += 1
            continue
    
    print("-" * 80)
    
    if successful_predictions == 0:
        print("ERROR: No successful predictions made!")
        return None
    
    # Calculate metrics
    model_predictions = np.array(model_predictions)
    baseline_predictions = np.array(baseline_predictions)
    actuals = np.array(actuals)
    model_errors = np.array(model_errors)
    baseline_errors = np.array(baseline_errors)

    rmse_model = calculate_rmse(model_predictions, actuals)
    rmse_baseline = calculate_rmse(baseline_predictions, actuals)
    mae_model = np.mean(model_errors)
    mae_baseline = np.mean(baseline_errors)
    std_error_model = np.std(model_errors)
    std_error_baseline = np.std(baseline_errors)
    correlation_model = np.corrcoef(model_predictions, actuals)[0, 1]
    correlation_baseline = np.corrcoef(baseline_predictions, actuals)[0, 1]
    
    print(f"\n{'='*80}")
    print(f"BACKTESTING RESULTS")
    print(f"{'='*80}")
    print(f"Total matches tested:       {len(unique_matches)}")
    print(f"Successful predictions:     {successful_predictions}")
    print(f"Failed predictions:         {failed_predictions}")
    print("\nMetrics (Model prediction):")
    print(f"  RMSE:                     {rmse_model:.4f}")
    print(f"  MAE (Mean Absolute Error):{mae_model:.4f}")
    print(f"  Std Dev of Error:         {std_error_model:.4f}")
    print(f"  Correlation:              {correlation_model:.4f}")
    print("\nMetrics (Baseline 2.2x):")
    print(f"  RMSE:                     {rmse_baseline:.4f}")
    print(f"  MAE (Mean Absolute Error):{mae_baseline:.4f}")
    print(f"  Std Dev of Error:         {std_error_baseline:.4f}")
    print(f"  Correlation:              {correlation_baseline:.4f}")
    print(f"{'='*80}\n")

    if comparison_rows:
        output_path = "backtest_dataset_comparison.csv"
        pd.DataFrame(comparison_rows).to_csv(output_path, index=False)
        print(f"Saved comparison CSV to {output_path}")
    
    return {
        'model': {
            'rmse': rmse_model,
            'mae': mae_model,
            'std_error': std_error_model,
            'correlation': correlation_model,
        },
        'baseline': {
            'rmse': rmse_baseline,
            'mae': mae_baseline,
            'std_error': std_error_baseline,
            'correlation': correlation_baseline,
        },
        'successful_predictions': successful_predictions,
        'failed_predictions': failed_predictions,
        'model_predictions': model_predictions,
        'baseline_predictions': baseline_predictions,
        'actuals': actuals,
        'model_errors': model_errors,
        'baseline_errors': baseline_errors
    }


def calculate_rmse(predictions, actuals):
    """Calculate RMSE between predictions and actuals."""
    return np.sqrt(np.mean((np.array(predictions) - np.array(actuals)) ** 2))


def backtest_on_txt_file(txt_file_path):
    """
    Process CSV strings from text file and perform predictions.
    
    Parameters:
    - txt_file_path: path to the text file with match CSV strings
    
    Returns:
    - dict: Statistics including RMSE for model and baseline
    """
    
    print("Loading match CSV strings from text file...")
    
    # Parse the text file to extract match data
    matches = {}
    current_match_id = None
    current_csv_lines = []
    
    try:
        with open(txt_file_path, 'r') as f:
            for line in f:
                if line.startswith('===== MATCH'):
                    # Save previous match if exists
                    if current_match_id is not None:
                        matches[current_match_id] = ''.join(current_csv_lines).strip()
                    
                    # Extract match_id from header like "===== MATCH 1527688 ====="
                    parts = line.strip().split()
                    # Format: ===== MATCH match_id =====
                    # So parts[2] should be the match_id
                    current_match_id = int(parts[2])
                    current_csv_lines = []
                else:
                    current_csv_lines.append(line)
            
            # Save last match
            if current_match_id is not None:
                matches[current_match_id] = ''.join(current_csv_lines).strip()
    
    except Exception as e:
        print(f"ERROR reading file: {str(e)}")
        return None
    
    print(f"Loaded {len(matches)} matches from text file")
    
    model_predictions = []
    baseline_predictions = []
    actuals = []
    model_errors = []
    baseline_errors = []
    comparison_rows = []
    failed_predictions = 0
    successful_predictions = 0
    
    print("\nRunning predictions...")
    print("-" * 80)
    
    for idx, (match_id, csv_string) in enumerate(matches.items()):
        try:
            # Parse CSV string
            df = pd.read_csv(StringIO(csv_string))

            if "innings" in df.columns:
                df = df[df["innings"] == 1].copy()
            
            if len(df) < 18:
                # Not enough data for first 3 overs
                failed_predictions += 1
                continue
            
            # Convert to list of dictionaries
            match_balls = df.to_dict('records')
            
            # Get actual 6 over score
            actual_score = get_actual_6_over_score(match_balls)
            
            # Baseline prediction: 2.2x runs in first 3 overs
            runs_3 = get_actual_3_over_score(match_balls)
            baseline_prediction = runs_3 * 2.2

            # Model prediction
            first_3_overs_csv = get_first_3_overs_csv(df)
            model_prediction = predict(f"Match {match_id}", first_3_overs_csv)

            if model_prediction is None:
                failed_predictions += 1
                continue
            
            # Store results
            model_predictions.append(model_prediction)
            baseline_predictions.append(baseline_prediction)
            actuals.append(actual_score)
            model_errors.append(abs(model_prediction - actual_score))
            baseline_errors.append(abs(baseline_prediction - actual_score))
            comparison_rows.append({
                "match_id": match_id,
                "actual_6_over": actual_score,
                "runs_3_over": runs_3,
                "model_prediction": float(model_prediction),
                "baseline_prediction": float(baseline_prediction),
                "model_error": float(model_errors[-1]),
                "baseline_error": float(baseline_errors[-1]),
            })
            successful_predictions += 1

            print(
                f"Match {match_id}: Actual={actual_score:.1f}, "
                f"Model={model_prediction:.2f}, Baseline(2.2x)={baseline_prediction:.2f}, "
                f"Model Err={model_errors[-1]:.2f}, Baseline Err={baseline_errors[-1]:.2f}"
            )
        
        except Exception as e:
            failed_predictions += 1
            print(f"Match {match_id}: ERROR - {str(e)}")
            continue
    
    print("-" * 80)
    
    if successful_predictions == 0:
        print("ERROR: No successful predictions made!")
        return None
    
    # Calculate metrics
    model_predictions = np.array(model_predictions)
    baseline_predictions = np.array(baseline_predictions)
    actuals = np.array(actuals)
    model_errors = np.array(model_errors)
    baseline_errors = np.array(baseline_errors)

    rmse_model = calculate_rmse(model_predictions, actuals)
    rmse_baseline = calculate_rmse(baseline_predictions, actuals)
    mae_model = np.mean(model_errors)
    mae_baseline = np.mean(baseline_errors)
    std_error_model = np.std(model_errors)
    std_error_baseline = np.std(baseline_errors)
    correlation_model = np.corrcoef(model_predictions, actuals)[0, 1]
    correlation_baseline = np.corrcoef(baseline_predictions, actuals)[0, 1]
    
    print(f"\n{'='*80}")
    print(f"BACKTESTING RESULTS (TXT FILE)")
    print(f"{'='*80}")
    print(f"Total matches tested:       {len(matches)}")
    print(f"Successful predictions:     {successful_predictions}")
    print(f"Failed predictions:         {failed_predictions}")
    print("\nMetrics (Model prediction):")
    print(f"  RMSE:                     {rmse_model:.4f}")
    print(f"  MAE (Mean Absolute Error):{mae_model:.4f}")
    print(f"  Std Dev of Error:         {std_error_model:.4f}")
    print(f"  Correlation:              {correlation_model:.4f}")
    print("\nMetrics (Baseline 2.2x):")
    print(f"  RMSE:                     {rmse_baseline:.4f}")
    print(f"  MAE (Mean Absolute Error):{mae_baseline:.4f}")
    print(f"  Std Dev of Error:         {std_error_baseline:.4f}")
    print(f"  Correlation:              {correlation_baseline:.4f}")
    print(f"{'='*80}\n")


    if comparison_rows:
        output_path = "backtest_txt_comparison.csv"
        pd.DataFrame(comparison_rows).to_csv(output_path, index=False)
        print(f"Saved comparison CSV to {output_path}")

    
    return {
        'model': {
            'rmse': rmse_model,
            'mae': mae_model,
            'std_error': std_error_model,
            'correlation': correlation_model,
        },
        'baseline': {
            'rmse': rmse_baseline,
            'mae': mae_baseline,
            'std_error': std_error_baseline,
            'correlation': correlation_baseline,
        },
        'successful_predictions': successful_predictions,
        'failed_predictions': failed_predictions,
        'model_predictions': model_predictions,
        'baseline_predictions': baseline_predictions,
        'actuals': actuals,
        'model_errors': model_errors,
        'baseline_errors': baseline_errors
    }


if __name__ == "__main__":
    # Run backtester on the combined cleaned dataset
    # You can adjust max_matches parameter to test on fewer matches for faster iteration
    
    # results = backtest_on_dataset('ipl_combined_cleaned.csv', max_matches=100)
  
    print("\n" + "="*80)
    print("BACKTESTER - RECENT MATCH DATA")
    print("="*80 + "\n")
    
    results_txt = backtest_on_txt_file('match_csv_strings.txt')
    # if results:
    #     print("Backtesting completed successfully!")
    if results_txt:
        print("Recent match predictions completed successfully!")
    else:
        print("Backtesting failed.")

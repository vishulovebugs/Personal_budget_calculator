import csv
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional


def prompt_float(prompt_text: str) -> float:
    """Prompt the user for a non-negative float. Re-prompt on invalid input."""
    while True:
        try:
            raw = input(prompt_text).strip()
            value = float(raw)
            if value < 0:
                print("Please enter a non-negative number.")
                continue
            return value
        except ValueError:
            print("Invalid number. Try again (e.g., 1234.56).")


def prompt_yes_no(prompt_text: str, default: bool = True) -> bool:
    suffix = "[Y/n]" if default else "[y/N]"
    while True:
        ans = input(f"{prompt_text} {suffix} ").strip().lower()
        if not ans:
            return default
        if ans in ("y", "yes"):
            return True
        if ans in ("n", "no"):
            return False
        print("Please answer y or n.")


def collect_income() -> Tuple[float, List[Tuple[str, float]]]:
    print("\nTell me where your money came from this period.")
    incomes: List[Tuple[str, float]] = []
    while True:
        name = input("- Income source name (press Enter when you're done): ").strip()
        if not name:
            break
        amount = prompt_float("  How much did this bring in? ")
        incomes.append((name, amount))
    # If none provided, ask for a single total income
    if not incomes:
        total_income = prompt_float("What was your total income? ")
        incomes.append(("Total", total_income))
    total = sum(a for _, a in incomes)
    return total, incomes


def collect_expenses() -> Tuple[float, Dict[str, float]]:
    print("\nNow let's list what you spent. Add as many categories as you like.")
    print("Ideas: Housing, Utilities, Food, Transport, Insurance, Debt, Subscriptions, Entertainment, Misc.")
    expenses: Dict[str, float] = {}
    while True:
        name = input("- Expense category (press Enter when you're done): ").strip()
        if not name:
            break
        amount = prompt_float("  How much did this cost? ")
        expenses[name] = expenses.get(name, 0.0) + amount
    # If none provided, allow zero expenses
    total = sum(expenses.values())
    return total, expenses


def generate_advice(total_income: float, expenses: Dict[str, float]) -> List[str]:
    advice: List[str] = []
    total_expenses = sum(expenses.values())
    remaining = total_income - total_expenses
    savings_rate = (remaining / total_income * 100.0) if total_income > 0 else 0.0

    if remaining < 0:
        advice.append("You're spending more than you earn right now. Let's find a few quick wins to cut or bring in a bit more.")
    elif savings_rate < 10:
        advice.append("Your savings rate is under 10%. Trimming some nice-to-haves or a small income bump would help.")
    elif savings_rate < 20:
        advice.append("Savings rate is below 20%. Pushing toward 20% gives you a stronger buffer.")
    else:
        advice.append("Nice! You're keeping a healthy savings rate.")

    def pct(category: str) -> float:
        amt = expenses.get(category, 0.0)
        return (amt / total_income * 100.0) if total_income > 0 else 0.0

    # Simple guideline thresholds (of income)
    thresholds = {
        "Housing": 30,
        "Food": 15,
        "Transport": 10,
        "Debt": 10,
        "Subscriptions": 5,
        "Entertainment": 10,
        "Misc": 5,
    }
    for cat, limit in thresholds.items():
        category_pct = pct(cat)
        if category_pct > 0 and category_pct > limit:
            advice.append(f"{cat} at {category_pct:.1f}% of income is a bit high vs the {limit}% guideline. Worth a review.")

    # Concentration risk: if any single category > 40% of total expenses
    for cat, amount in sorted(expenses.items(), key=lambda x: x[1], reverse=True):
        if total_expenses > 0 and (amount / total_expenses) * 100.0 > 40:
            advice.append(f"Heads up: {cat} takes more than 40% of all expenses. If possible, spread or reduce it.")
            break

    # Fixed vs discretionary hint if we can guess
    discretionary_like = ("Entertainment", "Dining", "Subscriptions", "Shopping", "Travel", "Misc")
    discretionary_total = sum(v for k, v in expenses.items() if k in discretionary_like)
    if total_income > 0:
        disc_pct_income = discretionary_total / total_income * 100.0
        if disc_pct_income > 15:
            advice.append("Discretionary spending is above 15% of income. A small trim here boosts savings fast.")

    return advice


def format_currency(amount: float) -> str:
    return f"$ {amount:,.2f}"


# -------------------- ML utilities --------------------

def load_history(csv_path: Path) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    if not csv_path.exists():
        return rows
    try:
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                try:
                    rows.append({
                        "total_income": float(r.get("total_income", "0") or 0.0),
                        "total_expenses": float(r.get("total_expenses", "0") or 0.0),
                        "remaining": float(r.get("remaining", "0") or 0.0),
                        "savings_rate_pct": float(r.get("savings_rate_pct", "0") or 0.0),
                    })
                except ValueError:
                    continue
    except Exception:
        return []
    return rows


def fit_linear_regression_gd(features: List[Tuple[float, float]], targets: List[float], epochs: int = 2000, learning_rate: float = 0.05) -> Optional[Dict[str, float]]:
    """Fit y = w1*x1 + w2*x2 + b using simple gradient descent on standardized features.
    Returns dict with weights and standardization stats, or None if not enough data."""
    n = len(features)
    if n < 5 or n != len(targets):
        return None

    # Standardize x1 (income) and x2 (expenses)
    x1_vals = [x for x, _ in features]
    x2_vals = [y for _, y in features]

    mean_x1 = sum(x1_vals) / n
    mean_x2 = sum(x2_vals) / n
    std_x1 = (sum((v - mean_x1) ** 2 for v in x1_vals) / max(n - 1, 1)) ** 0.5 or 1.0
    std_x2 = (sum((v - mean_x2) ** 2 for v in x2_vals) / max(n - 1, 1)) ** 0.5 or 1.0

    zx1 = [(v - mean_x1) / std_x1 for v in x1_vals]
    zx2 = [(v - mean_x2) / std_x2 for v in x2_vals]

    # Initialize weights
    w1 = 0.0
    w2 = 0.0
    b = sum(targets) / n  # start near mean target

    for _ in range(epochs):
        # Compute gradients
        dw1 = 0.0
        dw2 = 0.0
        db = 0.0
        for i in range(n):
            pred = w1 * zx1[i] + w2 * zx2[i] + b
            err = pred - targets[i]
            dw1 += err * zx1[i]
            dw2 += err * zx2[i]
            db += err
        dw1 /= n
        dw2 /= n
        db /= n

        # Update
        w1 -= learning_rate * dw1
        w2 -= learning_rate * dw2
        b -= learning_rate * db

    return {
        "w1": w1,
        "w2": w2,
        "b": b,
        "mean_x1": mean_x1,
        "mean_x2": mean_x2,
        "std_x1": std_x1,
        "std_x2": std_x2,
    }


def predict_remaining_from_model(model: Dict[str, float], income: float, expenses: float) -> float:
    zx1 = (income - model["mean_x1"]) / model["std_x1"]
    zx2 = (expenses - model["mean_x2"]) / model["std_x2"]
    return model["w1"] * zx1 + model["w2"] * zx2 + model["b"]


def kmeans_1d(values: List[float], k: int = 3, max_iter: int = 50) -> Optional[Tuple[List[float], List[int]]]:
    if not values or k <= 0:
        return None
    unique_vals = sorted(set(values))
    if len(unique_vals) < k:
        # Not enough distinct values
        return None

    # Initialize centroids at quantiles
    n = len(values)
    sorted_vals = sorted(values)
    centroids = [sorted_vals[int((i + 0.5) * n / k)] for i in range(k)]

    assignments = [0] * n
    for _ in range(max_iter):
        # Assign step
        changed = False
        for i, v in enumerate(values):
            nearest = min(range(k), key=lambda c: abs(v - centroids[c]))
            if assignments[i] != nearest:
                assignments[i] = nearest
                changed = True
        # Update step
        new_centroids: List[float] = []
        for c in range(k):
            cluster_points = [values[i] for i in range(n) if assignments[i] == c]
            if cluster_points:
                new_centroids.append(sum(cluster_points) / len(cluster_points))
            else:
                # Reinitialize empty cluster to a random point (choose median as fallback)
                new_centroids.append(sorted_vals[len(sorted_vals) // 2])
        if new_centroids == centroids:
            break
        centroids = new_centroids
        if not changed:
            break

    return centroids, assignments


# -------------------- Reporting --------------------

def write_report(report_path: Path, timestamp: str, total_income: float, total_expenses: float, remaining: float, incomes: List[Tuple[str, float]], expenses: Dict[str, float], advice: List[str], ml_prediction: Optional[float] = None, savings_rate_label: Optional[str] = None, savings_rate_centroids: Optional[List[float]] = None) -> None:
    lines: List[str] = []
    lines.append("Your Money Check-In")
    lines.append(f"Generated on {timestamp}")
    lines.append("")
    lines.append("What came in:")
    for name, amt in incomes:
        lines.append(f"- {name}: {format_currency(amt)}")
    lines.append(f"Total income: {format_currency(total_income)}")
    lines.append("")
    lines.append("What went out:")
    if expenses:
        for name, amt in sorted(expenses.items(), key=lambda x: x[0].lower()):
            lines.append(f"- {name}: {format_currency(amt)}")
    else:
        lines.append("- (none)")
    lines.append(f"Total spent: {format_currency(total_expenses)}")
    lines.append("")
    remaining_pct = (remaining / total_income * 100.0) if total_income > 0 else 0.0
    lines.append(f"Leftover this period: {format_currency(remaining)} ({remaining_pct:.1f}% of income)")

    # ML insights section
    lines.append("")
    lines.append("A quick read from your past entries:")
    if ml_prediction is not None:
        delta = remaining - ml_prediction
        trend_word = "above" if delta >= 0 else "below"
        lines.append(f"- I'd expect you to have about {format_currency(ml_prediction)} left. You're {trend_word} that by {format_currency(abs(delta))}.")
    else:
        lines.append("- Add a few more check-ins to unlock predictions.")

    if savings_rate_label is not None and savings_rate_centroids is not None:
        centers_sorted = sorted(savings_rate_centroids)
        lines.append(f"- Your savings vibe: {savings_rate_label} (typical groups: {[f'{c:.1f}%' for c in centers_sorted]})")
    else:
        lines.append("- We'll label your savings style after a few more entries.")

    lines.append("")
    lines.append("Friendly tips:")
    if advice:
        for idx, tip in enumerate(advice, 1):
            lines.append(f"{idx}. {tip}")
    else:
        lines.append("- You're on track. Keep going!")

    report_path.write_text("\n".join(lines), encoding="utf-8")


def append_history(csv_path: Path, timestamp: str, total_income: float, total_expenses: float, remaining: float) -> None:
    is_new = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["timestamp", "total_income", "total_expenses", "remaining", "savings_rate_pct"])
        savings_rate = (remaining / total_income * 100.0) if total_income > 0 else 0.0
        writer.writerow([timestamp, f"{total_income:.2f}", f"{total_expenses:.2f}", f"{remaining:.2f}", f"{savings_rate:.2f}"])


# -------------------- Main --------------------

def main() -> None:
    print("Personal Business Calculator")
    print("Hey! Let's do a quick money check-in: what came in and what went out.")

    total_income, incomes = collect_income()
    total_expenses, expenses = collect_expenses()

    remaining = total_income - total_expenses
    advice = generate_advice(total_income, expenses)

    print("\nYour snapshot")
    print("-" * 40)
    print(f"Income:    {format_currency(total_income)}")
    print(f"Spending:  {format_currency(total_expenses)}")
    print(f"Leftover:  {format_currency(remaining)}")

    print("\nSuggestions:")
    if advice:
        for idx, tip in enumerate(advice, 1):
            print(f"{idx}. {tip}")
    else:
        print("You're on track. Keep going!")

    # Prepare file paths
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    safe_ts_for_filename = datetime.now().strftime("%Y%m%d_%H%M%S")

    out_dir = Path.cwd()
    report_file = out_dir / f"personal_report_{safe_ts_for_filename}.txt"
    history_csv = out_dir / "personal_calculator_history.csv"

    # ML section: attempt to learn from history
    ml_prediction: Optional[float] = None
    savings_label: Optional[str] = None
    savings_centroids: Optional[List[float]] = None

    history_rows = load_history(history_csv)
    if len(history_rows) >= 5:
        # Regression: predict remaining from income and expenses
        feats = [(row["total_income"], row["total_expenses"]) for row in history_rows]
        targets = [row["remaining"] for row in history_rows]
        model = fit_linear_regression_gd(feats, targets)
        if model is not None:
            ml_prediction = predict_remaining_from_model(model, total_income, total_expenses)

        # Clustering: savings rate behavior
        savings_rates = [row["savings_rate_pct"] for row in history_rows]
        km_out = kmeans_1d(savings_rates, k=3)
        if km_out is not None:
            centers, _assign = km_out
            # Determine label for current savings rate
            current_savings_rate = (remaining / total_income * 100.0) if total_income > 0 else 0.0
            # Find nearest center
            nearest_idx = min(range(len(centers)), key=lambda c: abs(current_savings_rate - centers[c]))
            # Sort centers to label low/medium/high by value
            sorted_centers = sorted((val, idx) for idx, val in enumerate(centers))
            order_map = {idx: rank for rank, (_val, idx) in enumerate(sorted_centers)}
            rank = order_map[nearest_idx]
            if rank == 0:
                savings_label = "Low saver"
            elif rank == 1:
                savings_label = "Moderate saver"
            else:
                savings_label = "High saver"
            savings_centroids = centers

    # Save artifacts
    try:
        write_report(
            report_file,
            timestamp,
            total_income,
            total_expenses,
            remaining,
            incomes,
            expenses,
            advice,
            ml_prediction=ml_prediction,
            savings_rate_label=savings_label,
            savings_rate_centroids=savings_centroids,
        )
        append_history(history_csv, timestamp, total_income, total_expenses, remaining)
        print(f"\nSaved your report to: {report_file}")
        print(f"Also updated your history: {history_csv}")
        # Print ML insights to console as well
        print("\nFrom your past entries:")
        if ml_prediction is not None:
            delta = remaining - ml_prediction
            trend_word = "above" if delta >= 0 else "below"
            print(f"- I'd expect about {format_currency(ml_prediction)} leftover; you're {trend_word} by {format_currency(abs(delta))}.")
        else:
            print("- Add a few more check-ins to unlock predictions.")
        if savings_label is not None and savings_centroids is not None:
            centers_sorted = sorted(savings_centroids)
            print(f"- Savings vibe: {savings_label} (groups: {[f'{c:.1f}%' for c in centers_sorted]})")
        else:
            print("- We'll label your savings style after a few more entries.")
    except Exception as exc:
        print(f"Failed to save files: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nOperation cancelled by user.")
        sys.exit(130)

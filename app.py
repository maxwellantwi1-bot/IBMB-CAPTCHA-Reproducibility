from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
import csv
import os
import shutil
import tempfile

from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    session,
    redirect,
    url_for
)

from database.db_connection import get_db
from modules.challenge_generator import (
    generate_challenge,
    generate_harder_challenge
)
from modules.feature_extraction import extract_behavioral_features_only
from modules.ml_scoring import compute_ml_score
from modules.decision_module import make_decision, final_decision

import modules.logger as logger


app = Flask(__name__)
app.secret_key = os.environ.get("IMBC_SECRET_KEY") or os.urandom(32)

db = get_db()


# --------------------------------------------------
# SAVE CAPTCHA RESULTS TO MONGODB
# --------------------------------------------------

# Resolve paths relative to app.py, regardless of terminal working directory.
CSV_FILE = Path(__file__).resolve().parent / "datasets" / "human_dataset.csv"
CSV_LOCK = Lock()  # Serializes threads within this single Flask process.
CSV_COLUMNS = [
    "timestamp", "stage", "captcha_accuracy", "image_correct", "final_score", "decision",
    "mouse_path_len", "click_count", "time_taken"
]


def append_captcha_csv(record):
    """Append one stage; preserve the header and existing rows of an older CSV."""
    try:
        with CSV_LOCK:
            CSV_FILE.parent.mkdir(parents=True, exist_ok=True)
            has_content = CSV_FILE.exists() and CSV_FILE.stat().st_size > 0
            columns = CSV_COLUMNS
            if has_content:
                with CSV_FILE.open("r", newline="", encoding="utf-8-sig") as file:
                    columns = next(csv.reader(file), [])
                required = {"mouse_path_len", "click_count", "time_taken", "decision"}
                if (not required.issubset(columns) or any(not c for c in columns)
                        or len(columns) != len(set(columns))):
                    raise ValueError(
                        "Existing CSV header is incompatible. Back up the CSV and "
                        "rename it before retrying; no existing rows were changed."
                    )

            if has_content and "captcha_accuracy" not in columns:
                # Upgrade the existing schema without guessing historical accuracy.
                upgraded_columns = columns + ["captcha_accuracy"]
                backup = CSV_FILE.with_name(
                    CSV_FILE.name + ".before_accuracy_" +
                    datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f") + ".bak"
                )
                shutil.copy2(CSV_FILE, backup)
                temporary = None
                try:
                    with tempfile.NamedTemporaryFile(
                        mode="w", newline="", encoding="utf-8",
                        dir=CSV_FILE.parent, delete=False
                    ) as output:
                        temporary = Path(output.name)
                        writer = csv.DictWriter(output, fieldnames=upgraded_columns)
                        writer.writeheader()
                        with CSV_FILE.open("r", newline="", encoding="utf-8-sig") as old:
                            reader = csv.DictReader(old)
                            for old_row in reader:
                                if None in old_row:
                                    raise ValueError("Existing CSV has malformed rows; original preserved.")
                                old_row["captcha_accuracy"] = ""
                                writer.writerow(old_row)
                        output.flush()
                        os.fsync(output.fileno())
                    os.replace(temporary, CSV_FILE)
                    columns = upgraded_columns
                    logger.log_event(f"Added captcha_accuracy column. Backup: {backup}")
                finally:
                    if temporary is not None and temporary.exists():
                        temporary.unlink()

            # Do not invent score1 or ground_truth values.
            # A model decision is not a verified label.
            row = {column: record.get(column, "") for column in columns}
            if "timestamp" in row:
                row["timestamp"] = record["timestamp"].isoformat()
            if "image_correct" in row:
                row["image_correct"] = int(record["image_correct"])

            # Ensure an older CSV without a trailing newline remains valid.
            needs_newline = False
            if has_content:
                with CSV_FILE.open("rb") as file:
                    file.seek(-1, os.SEEK_END)
                    needs_newline = file.read(1) not in (b"\n", b"\r")

            with CSV_FILE.open("a", newline="", encoding="utf-8") as file:
                if needs_newline:
                    file.write("\n")
                writer = csv.DictWriter(file, fieldnames=columns)
                if not has_content:
                    writer.writeheader()
                writer.writerow(row)
                file.flush()
                os.fsync(file.fileno())

        logger.log_event(f"Stage {record['stage']} saved to CSV: {CSV_FILE}")
        return True
    except Exception as error:
        logger.log_event(f"CSV save failed: {error}", level="ERROR")
        return False


def save_captcha_log(stage, features, score, image_correct, decision, captcha_accuracy):
    """Attempt CSV and MongoDB independently; report each result accurately."""
    record = {
        "timestamp": datetime.now(timezone.utc),
        "stage": int(stage),
        "final_score": float(score),
        "image_correct": bool(image_correct),
        "captcha_accuracy": float(captcha_accuracy),
        "decision": decision,
        "mouse_path_len": int(features.get("mouse_path_len", 0)),
        "click_count": int(features.get("click_count", 0)),
        "time_taken": float(features.get("time_taken", 0))
    }

    # Save locally first, so a database connection failure cannot skip CSV.
    csv_saved = append_captcha_csv(record)
    database_saved = False
    try:
        if db is None:
            raise RuntimeError("Database is unavailable")
        result = db.logs.insert_one(dict(record))
        database_saved = bool(result.acknowledged)
        logger.log_event(
            f"Stage {stage} saved to MongoDB: {result.inserted_id}"
        )
    except Exception as error:
        logger.log_event(f"MongoDB save failed: {error}", level="ERROR")

    return {"database": database_saved, "csv": csv_saved}


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

@app.route("/")
def index():
    session.clear()
    logger.log_event("User visited the home page")
    return render_template("index.html")


# --------------------------------------------------
# FIRST CAPTCHA PAGE
# --------------------------------------------------

@app.route("/captcha")
def captcha():
    # Start a new verification attempt.
    session.clear()

    challenge = generate_challenge()

    if not challenge.get("images") or not challenge.get("answers"):
        return (
            "Could not generate a valid CAPTCHA. Check the image "
            "category folders inside static/images.",
            500
        )

    session["answers1"] = challenge["answers"]
    session["stage"] = "first"

    logger.log_event("First CAPTCHA challenge displayed")

    return render_template(
        "captcha.html",
        images=challenge["images"],
        label=challenge["label"]
    )


# --------------------------------------------------
# SUBMIT FIRST CAPTCHA
# --------------------------------------------------

@app.route("/submit", methods=["POST"])
def submit():
    if session.get("stage") != "first" or "answers1" not in session:
        return jsonify({
            "error": "No active first challenge. Please restart verification."
        }), 400

    data = request.get_json(silent=True)

    if not isinstance(data, dict) or not isinstance(data.get("clicks"), list):
        return jsonify({
            "error": "Invalid CAPTCHA submission."
        }), 400

    selected = data["clicks"]

    # Validate image indices before comparing selections.
    if any(type(index) is not int for index in selected):
        return jsonify({
            "error": "Image selections must contain integer indices."
        }), 400

    correct_answers = session.pop("answers1")
    session["stage"] = "processing_first"

    # All correct images must be selected, with no incorrect images.
    selected_set = set(selected)
    correct_set = set(correct_answers)
    image_correct = selected_set == correct_set
    # Jaccard selection accuracy: correct selections / all selected or required.
    # Penalizes both missed targets and extra selections, unlike recall alone.
    union = selected_set | correct_set
    captcha_accuracy = len(selected_set & correct_set) / len(union) if union else 0.0

    features = extract_behavioral_features_only(data)
    score = float(compute_ml_score(features))

    # Preserve the existing incorrect-selection penalty.
    if not image_correct:
        score *= 0.3

    decision = make_decision(score)

    logger.log_event(
        f"Stage 1: score={score:.4f}, "
        f"image_correct={image_correct}, decision={decision}"
    )

    if decision == "Human":
        session["verified"] = True
        session["stage"] = "complete"

    elif decision == "Uncertain":
        session["verified"] = False
        session["stage"] = "second_ready"

    else:
        session["verified"] = False
        session["stage"] = "failed"

    saved = save_captcha_log(
        stage=1,
        features=features,
        score=score,
        image_correct=image_correct,
        decision=decision,
        captcha_accuracy=captcha_accuracy
    )

    return jsonify({
        "score": score,
        "image_correct": image_correct,
        "captcha_accuracy": captcha_accuracy,
        "decision": decision,
        "saved_to_database": saved["database"],
        "saved_to_csv": saved["csv"]
    })


# --------------------------------------------------
# SECOND CAPTCHA PAGE
# --------------------------------------------------

@app.route("/challenge2")
def challenge2():
    if session.get("stage") != "second_ready":
        return redirect(url_for("index"))

    challenge = generate_harder_challenge()

    if not challenge.get("images") or not challenge.get("answers"):
        return (
            "Could not generate the second CAPTCHA. Check the image "
            "category folders inside static/images.",
            500
        )

    session["answers2"] = challenge["answers"]
    session["stage"] = "second"

    logger.log_event("Second CAPTCHA challenge displayed")

    return render_template(
        "challenge2.html",
        images=challenge["images"],
        label=challenge["label"]
    )


# --------------------------------------------------
# SUBMIT SECOND CAPTCHA
# --------------------------------------------------

@app.route("/submit2", methods=["POST"])
def submit2():
    if session.get("stage") != "second" or "answers2" not in session:
        return jsonify({
            "error": "No active second challenge. Please restart verification."
        }), 400

    data = request.get_json(silent=True)

    if not isinstance(data, dict) or not isinstance(data.get("clicks"), list):
        return jsonify({
            "error": "Invalid CAPTCHA submission."
        }), 400

    selected = data["clicks"]

    if any(type(index) is not int for index in selected):
        return jsonify({
            "error": "Image selections must contain integer indices."
        }), 400

    correct_answers = session.pop("answers2")
    session["stage"] = "processing_second"

    selected_set = set(selected)
    correct_set = set(correct_answers)
    image_correct = selected_set == correct_set
    # Jaccard selection accuracy: correct selections / all selected or required.
    # Penalizes both missed targets and extra selections, unlike recall alone.
    union = selected_set | correct_set
    captcha_accuracy = len(selected_set & correct_set) / len(union) if union else 0.0

    features = extract_behavioral_features_only(data)
    score = float(compute_ml_score(features))

    if not image_correct:
        score *= 0.3

    decision = final_decision(score)

    # Persistent uncertainty after Stage 2 is rejected.
    if decision == "Uncertain":
        decision = "Bot"

    logger.log_event(
        f"Stage 2: score={score:.4f}, "
        f"image_correct={image_correct}, decision={decision}"
    )

    if decision == "Human":
        session["verified"] = True
        session["stage"] = "complete"

    else:
        session["verified"] = False
        session["stage"] = "failed"

    saved = save_captcha_log(
        stage=2,
        features=features,
        score=score,
        image_correct=image_correct,
        decision=decision,
        captcha_accuracy=captcha_accuracy
    )

    return jsonify({
        "score": score,
        "image_correct": image_correct,
        "captcha_accuracy": captcha_accuracy,
        "decision": decision,
        "saved_to_database": saved["database"],
        "saved_to_csv": saved["csv"]
    })


# --------------------------------------------------
# FINAL PAGE
# --------------------------------------------------

@app.route("/MainPage")
def mainpage():
    if not session.get("verified"):
        return redirect(url_for("index"))

    logger.log_event("Verified user reached MainPage")
    return render_template("MainPage.html")


# --------------------------------------------------
# START THE APPLICATION
# --------------------------------------------------

if __name__ == "__main__":
    logger.log_event("CAPTCHA application started")
    app.run(
        debug=False,
        host="127.0.0.1",
        port=8080
    )

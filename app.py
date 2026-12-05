
from datetime import date, timedelta

from flask import Flask, render_template, request, jsonify

from machine_learning.predict_price import (
    load_model,
    get_database_options,
    get_markets,
    create_features,
    supabase,
    fetch_all
)

app = Flask(__name__)


def get_dashboard_data():

    records = fetch_all(
        supabase.table("agricultural_prices")
        .select("crop_name,state,market_name,modal_price")
    )

    stats = {
        "records": len(records),
        "crops": len(set(
            row["crop_name"] for row in records
            if row.get("crop_name")
        )),
        "states": len(set(
            row["state"] for row in records
            if row.get("state")
        )),
        "markets": len(set(
            row["market_name"] for row in records
            if row.get("market_name")
        )),
        "average_price": 0
    }

    prices = [
        float(row["modal_price"])
        for row in records
        if row.get("modal_price") is not None
    ]

    if prices:
        stats["average_price"] = sum(prices) / len(prices)

    crop_prices = {}

    for row in records:
        crop = row.get("crop_name")
        price = row.get("modal_price")

        if crop and price is not None:
            crop_prices.setdefault(crop, []).append(float(price))

    top_crops = sorted(
        [
            (crop, round(sum(values) / len(values), 2))
            for crop, values in crop_prices.items()
        ],
        key=lambda item: item[1],
        reverse=True
    )[:8]

    return stats, top_crops


@app.route("/")
def dashboard():

    stats, top_crops = get_dashboard_data()

    return render_template(
        "dashboard.html",
        stats=stats,
        top_crops=top_crops
    )


@app.route("/predict", methods=["GET", "POST"])
def predict():

    crops, states, seasons = get_database_options()

    selected_state = request.values.get("state", "")

    markets = (
        get_markets(selected_state)
        if selected_state in states
        else []
    )

    result = None
    error = None

    if request.method == "POST" and request.form.get("action") == "predict":

        crop = request.form.get("crop", "")
        state = selected_state
        market = request.form.get("market", "")
        season = request.form.get("season", "")

        try:
            days = int(request.form.get("days", "7"))

            if days not in [7, 15, 30]:
                raise ValueError("Choose 7, 15 or 30 days.")

            if crop not in crops:
                raise ValueError("Invalid crop selection.")

            if state not in states:
                raise ValueError("Invalid state selection.")

            if market not in markets:
                raise ValueError("Invalid market selection.")

            if season not in seasons:
                raise ValueError("Invalid season selection.")

            target_date = date.today() + timedelta(days=days)

            features = create_features(
                crop,
                state,
                market,
                season,
                target_date
            )

            model = load_model()

            predicted_price = max(
                0,
                float(model.predict(features)[0])
            )

            result = {
                "crop": crop,
                "state": state,
                "market": market,
                "season": season,
                "days": days,
                "target_date": target_date.strftime("%d %B %Y"),
                "price": round(predicted_price, 2)
            }

        except (ValueError, TypeError) as exc:
            error = str(exc)

        except Exception:
            app.logger.exception("Prediction failed")
            error = "Prediction could not be completed. Check the model and database connection."

    return render_template(
        "predict.html",
        crops=crops,
        states=states,
        seasons=seasons,
        markets=markets,
        selected_state=selected_state,
        result=result,
        error=error
    )


@app.route("/health")
def health():

    try:
        response = (
            supabase.table("agricultural_prices")
            .select("record_id")
            .limit(1)
            .execute()
        )

        return jsonify({
            "status": "running",
            "database": "connected",
            "database_has_records": len(response.data) > 0
        })

    except Exception:
        app.logger.exception("Database health check failed")

        return jsonify({
            "status": "error",
            "database": "disconnected"
        }), 500


@app.route("/api/options")
def api_options():

    try:
        crops, states, seasons = get_database_options()

        return jsonify({
            "crops": crops,
            "states": states,
            "seasons": seasons
        })

    except Exception:
        app.logger.exception("Options API failed")
        return jsonify({"error": "Could not retrieve options"}), 500


@app.route("/api/markets")
def api_markets():

    state = request.args.get("state", "")

    try:
        _, states, _ = get_database_options()

        if state not in states:
            return jsonify({"error": "Invalid state"}), 400

        return jsonify({
            "state": state,
            "markets": get_markets(state)
        })

    except Exception:
        app.logger.exception("Markets API failed")
        return jsonify({"error": "Could not retrieve markets"}), 500


@app.route("/api/predict", methods=["POST"])
def api_predict():

    data = request.get_json(silent=True) or {}

    crop = data.get("crop", "")
    state = data.get("state", "")
    market = data.get("market", "")
    season = data.get("season", "")
    days = data.get("days", 7)

    try:
        days = int(days)

        if days not in [7, 15, 30]:
            return jsonify({"error": "Choose 7, 15 or 30 days"}), 400

        crops, states, seasons = get_database_options()

        if crop not in crops:
            return jsonify({"error": "Invalid crop"}), 400

        if state not in states:
            return jsonify({"error": "Invalid state"}), 400

        if season not in seasons:
            return jsonify({"error": "Invalid season"}), 400

        markets = get_markets(state)

        if market not in markets:
            return jsonify({"error": "Invalid market"}), 400

        target_date = date.today() + timedelta(days=days)

        features = create_features(
            crop, state, market, season, target_date
        )

        model = load_model()
        price = max(0, float(model.predict(features)[0]))

        return jsonify({
            "crop": crop,
            "state": state,
            "market": market,
            "season": season,
            "days": days,
            "target_date": target_date.isoformat(),
            "predicted_price": round(price, 2),
            "unit": "INR per quintal",
            "note": "Experimental estimate from a model trained on synthetic data."
        })

    except (ValueError, TypeError):
        return jsonify({"error": "Invalid request data"}), 400

    except Exception:
        app.logger.exception("Prediction API failed")
        return jsonify({"error": "Prediction failed"}), 500


if __name__ == "__main__":

    print("Starting Agricultural Price Prediction Website...")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )

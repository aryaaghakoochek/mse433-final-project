"""
Train and persist the LightGBM bike-demand forecaster.

By default this script trains from the currently configured demand-profile source.
If `data/citibike_demand_profiles.json` exists, it will use that file. Otherwise it
falls back to the bundled starter profiles in `services/demand_model.py`.

Example:
    PYTHONPATH=. .venv/bin/python scripts/train_demand_model.py
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services import demand_model


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the LightGBM demand forecaster.")
    parser.add_argument(
        "--output",
        default=str(demand_model.DEMAND_MODEL_PATH),
        help="Path for the saved LightGBM model bundle.",
    )
    args = parser.parse_args()

    profiles = demand_model.load_historical_demand_profiles()
    bundle = demand_model._train_lightgbm_bundle(profiles)
    if not bundle:
        raise SystemExit("LightGBM bundle could not be trained.")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    demand_model.joblib.dump(bundle, output_path)

    metadata = bundle.get("metadata", {})
    print(json.dumps(
        {
            "status": "ok",
            "output_path": str(output_path),
            "model_family": metadata.get("model_family"),
            "display_name": metadata.get("display_name"),
            "trained_from_source": metadata.get("trained_from_source"),
            "training_rows": metadata.get("training_rows"),
            "trip_rows_used": metadata.get("trip_rows_used"),
            "zone_count": metadata.get("zone_count"),
        },
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# Citi Bike Rebalancing DSS

This repository contains a bike-share rebalancing decision support system for Citi Bike NYC.

The project combines:

- live Citi Bike GBFS station data
- live weather context from the National Weather Service
- optional live traffic context from 511NY
- a LightGBM demand forecasting layer
- a Neo4j context graph
- a mixed-integer optimization model for move selection
- a local Qwen/Ollama explanation layer

The goal is to help an operator answer:

- where is the network under the most pressure right now?
- which stations can safely donate bikes?
- should operations monitor, make one move, or make a coordinated plan?
- why was that plan chosen?

## What The App Looks Like

The Streamlit app has four main tabs:

- `Control Room`
  - live system snapshot, map, and station tables
- `Recommended Moves`
  - hourly shortlist of worthwhile live moves
  - current highest-value plan
  - Mr. Know It All's Qwen-based explanation
- `Decision History`
  - recent graph-backed decisions and trace queries
- `About`
  - architecture, setup, folder structure, and reproducibility notes

## Quick Start

### 1. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Create `.env`

```bash
cp .env.example .env
```

Then fill in:

- `NEO4J_URI`
- `NEO4J_USERNAME`
- `NEO4J_PASSWORD`
- optional `NY_TRAFFIC_API_KEY`

By default the app expects:

- local Ollama at `http://127.0.0.1:11434`
- model `qwen3:8b`

### 4. Test Neo4j connectivity

```bash
PYTHONPATH=. .venv/bin/python scripts/test_neo4j.py
```

### 5. Seed the graph

```bash
PYTHONPATH=. .venv/bin/python scripts/load_knowledge_base.py
PYTHONPATH=. .venv/bin/python scripts/enrich_knowledge_base.py
```

This creates:

- rule categories
- operational rules
- zones
- depots
- seeded precedent decisions

### 6. Start the backend

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

### 7. Start the frontend

```bash
streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

### 8. Open the app

- Streamlit: [http://127.0.0.1:8501](http://127.0.0.1:8501)
- FastAPI health: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
- FastAPI docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

## Folder Structure

The files that matter for this project are:

```text
context-graphs/
├── app.py                         FastAPI entrypoint
├── streamlit_app.py               Streamlit UI
├── README.md                      professor-facing project guide
├── QUICKSTART.md                  short command reference
├── DEPLOYMENT.md                  deployment notes
├── requirements.txt               Python dependencies
├── .env.example                   required environment variables
├── Config/
│   ├── llm.py                     LangChain + Ollama configuration
│   └── neo4j.py                   Neo4j connection helpers
├── services/
│   ├── orchestration.py           end-to-end planning pipeline
│   ├── demand_model.py            LightGBM forecasting + station adjustment
│   ├── graph.py                   Neo4j sync, queries, and trace persistence
│   └── mobility_data.py           live GBFS, weather, and traffic ingestion
├── scripts/
│   ├── load_knowledge_base.py     seeds rules into Neo4j
│   ├── enrich_knowledge_base.py   seeds zones, depots, and precedents
│   ├── build_demand_profiles.py   builds zone demand profiles from trip CSVs
│   ├── train_demand_model.py      trains and saves the LightGBM bundle
│   ├── test_neo4j.py              connectivity smoke test
│   └── smoke_decision.py          writes and reads a sample decision
├── data/
│   └── citibike_demand_profiles.json
└── models/
    └── citibike_demand_lgbm.joblib
```

## How To Reproduce The Main Figures And Results

This is a live system, so exact station names and rankings can change by time of day, traffic conditions, weather, and the current Citi Bike snapshot.

What is reproducible is:

- the application workflow
- the architecture
- the figure types
- the graph trace structure
- the forecasting pipeline
- the optimization logic

### A. Reproduce the live network figure

1. Start the app.
2. Open `Control Room`.
3. View `Live Network Map`.

This reproduces the whole-city live station state figure.

### B. Reproduce the live recommendation figure

1. Open `Recommended Moves`.
2. Wait for the feed to load.
3. Inspect:
   - `Current Highest-Value Plan`
   - `Worthwhile Live Move Opportunities`
   - `Mr. Know It All`
   - `Live Move Map`

This reproduces the main decision-support output of the project.

### C. Reproduce a full decision trace in Neo4j

Because the main UI is now feed-driven, the cleanest way to reproduce a full decision trace is to call the prompt-path API once.

Example:

```bash
curl -s -X POST http://127.0.0.1:8000/decide \
  -H "Content-Type: application/json" \
  -d '{
    "request": "Look over the system and tell me where we should focus right now.",
    "evidence": [],
    "actor": "mobility_planner_ui"
  }'
```

Then:

1. open `Decision History`
2. expand the newest decision
3. copy the generated Cypher trace query
4. paste it into Neo4j Browser

That reproduces the graph trace figure.

### D. Reproduce the forecasting layer

The project already includes:

- [data/citibike_demand_profiles.json](/Users/aryaaghakoochek/Desktop/Context%20Graph/context-graphs/data/citibike_demand_profiles.json)
- [models/citibike_demand_lgbm.joblib](/Users/aryaaghakoochek/Desktop/Context%20Graph/context-graphs/models/citibike_demand_lgbm.joblib)

If you want to rebuild them:

1. Build zone demand profiles from trip CSVs:

```bash
PYTHONPATH=. .venv/bin/python scripts/build_demand_profiles.py \
  --input-glob "tripdata/*.csv" \
  --output data/citibike_demand_profiles.json
```

2. Retrain the LightGBM bundle:

```bash
PYTHONPATH=. .venv/bin/python scripts/train_demand_model.py
```

### E. Reproduce the backend checks

Health check:

```bash
curl -s http://127.0.0.1:8000/health
```

Live overview:

```bash
curl -s http://127.0.0.1:8000/live-overview
```

Recommended moves feed:

```bash
curl -s "http://127.0.0.1:8000/recommended-moves?limit=10"
```

Neo4j smoke test:

```bash
PYTHONPATH=. .venv/bin/python scripts/test_neo4j.py
```

## Architecture In One Pass

The backend runs as a layered DSS:

1. live data ingestion
2. time-aware demand forecasting
3. Neo4j context sync
4. graph-derived candidate generation
5. deterministic move scoring
6. mixed-integer optimization
7. Qwen explanation
8. graph trace persistence

In one line:

**live city state -> forecast -> graph-organized options -> MIP plan selection -> AI explanation**

## What Each Core File Does

| File | Role |
| --- | --- |
| [app.py](/Users/aryaaghakoochek/Desktop/Context%20Graph/context-graphs/app.py) | FastAPI endpoints |
| [streamlit_app.py](/Users/aryaaghakoochek/Desktop/Context%20Graph/context-graphs/streamlit_app.py) | Streamlit dashboard and figures |
| [services/orchestration.py](/Users/aryaaghakoochek/Desktop/Context%20Graph/context-graphs/services/orchestration.py) | main decision pipeline and MIP planner |
| [services/demand_model.py](/Users/aryaaghakoochek/Desktop/Context%20Graph/context-graphs/services/demand_model.py) | LightGBM forecasting and station-level adjustment |
| [services/graph.py](/Users/aryaaghakoochek/Desktop/Context%20Graph/context-graphs/services/graph.py) | Neo4j graph sync, candidate queries, decision trace persistence |
| [services/mobility_data.py](/Users/aryaaghakoochek/Desktop/Context%20Graph/context-graphs/services/mobility_data.py) | live Citi Bike, weather, and traffic ingestion |

## Important Notes For Evaluation

- The system uses live external feeds, so exact outputs change over time.
- The traffic layer is optional and degrades gracefully if no 511NY key is present.
- The forecasting model is zone-level LightGBM with station-level adjustment, not a separate model per station.
- The planner is a mixed-integer optimization model, not a pure rule engine.
- Neo4j is part of the working decision loop, not only a storage layer.

## Optional Smoke Test

To verify graph read/write quickly:

```bash
PYTHONPATH=. .venv/bin/python scripts/smoke_decision.py
```

## Deployment

If you need deployment notes, see:

- [QUICKSTART.md](/Users/aryaaghakoochek/Desktop/Context%20Graph/context-graphs/QUICKSTART.md)
- [DEPLOYMENT.md](/Users/aryaaghakoochek/Desktop/Context%20Graph/context-graphs/DEPLOYMENT.md)
- [READY_TO_DEPLOY.md](/Users/aryaaghakoochek/Desktop/Context%20Graph/context-graphs/READY_TO_DEPLOY.md)

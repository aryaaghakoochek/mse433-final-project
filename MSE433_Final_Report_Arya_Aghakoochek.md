# University of Waterloo
# Department of Management Sciences and Engineering
# MSE 433: Analytics and Decision Systems

## Final Project: Bike Share Rebalancing Decision Support System

**Arya Aghakoochek**  
**Student Number:** 20931826  
**Course:** MSE 433

## Executive Summary

Bike-share systems are difficult to rebalance because the network changes continuously, demand varies by time and place, and operational decisions must be made before service failures become visible to riders. A planner who acts too late sees bike-short stations, blocked return stations, and unnecessary truck movement. A planner who acts too aggressively creates churn and may strip bikes from stations that will soon need them. The goal of this project is therefore to build a decision support system (DSS) that can observe the live Citi Bike network, forecast near-term demand, identify feasible donor-target corridors, and recommend whether operations should monitor conditions, execute a single move, or perform a coordinated multi-move plan.

The system developed in this project combines live Citi Bike GBFS data, weather context from the National Weather Service, optional traffic events from 511NY, a LightGBM-based demand forecasting layer, a Neo4j context graph, a mixed-integer linear programming (MILP) optimization model, and a local Qwen/Ollama explanation layer. The architecture is intentionally layered so that the large language model does not directly choose the final rebalance move. Instead, the LLM is used in two narrow roles: first, to parse natural-language operator requests into structured intent when the prompt path is used; and second, to explain the already selected plan in readable language. The actual recommendation is produced by the deterministic middle of the system: live context construction, forecasting, graph retrieval, scoring, and optimization.

The final artifact is a graph-centered mobility DSS with two entry paths. The first is a prompt-driven decision path for full one-off recommendations and Neo4j trace capture. The second is the Recommended Moves live feed, which behaves like an always-on hourly network scan and surfaces the highest-value current plan along with a shortlist of worthwhile alternatives and a Qwen-generated "Mr. Know It All" explanation. This makes the system useful both as an analytical prototype and as a demonstration of how forecasting, optimization, graph modeling, and human-facing AI explanation can be combined in a practical operations setting.

## 1. Problem Statement

### 1.1 Problem Definition

Citi Bike operations face a dynamic allocation problem: bikes must be repositioned across the network so that future rider demand can be served without overusing donor stations or wasting truck effort. In practice, stations can fail in two opposite ways:

- **Bike shortage:** riders arrive to a station with too few available bikes.
- **Dock shortage:** riders arrive to return a bike but find too few open docks.

These failures are local, time-sensitive, and costly from a service perspective. A network can look healthy overall while still failing at the station level. The real operational question is therefore not simply "which station has the fewest bikes?" but rather:

- which target stations are likely to become service risks soon
- which source stations can safely donate bikes
- how much should be moved
- whether the system justifies no move, one move, or a coordinated plan

The challenge is amplified by three factors. First, demand is highly time-dependent. Midtown and Lower Manhattan do not behave the same way at 8 AM, 1 PM, or midnight. Second, current live state alone is not sufficient; a station that looks healthy right now may become problematic over the next hour. Third, execution has costs. A theoretically helpful move may be dominated by travel distance, traffic delay, overlap with another move, or the fact that the donor station will itself need bikes soon.

This project addresses that problem by developing a short-horizon, graph-centered decision support system that converts live operational context into explainable move recommendations.

### 1.2 Objective

The operational objective is to reduce near-term service failures while avoiding unnecessary rebalance effort. At the system level, this can be summarized as:

**Objective:** maximize useful shortage relief and service protection over the active forecast window while minimizing execution cost, overlap, and unnecessary plan complexity.

Because this is a live decision-support project rather than a closed offline optimization benchmark, the objective is implemented through a portfolio score and MILP model rather than a single pure business metric.

### 1.3 Key Performance Indicators

The system is designed around the following KPIs:

- **Projected bike shortage:** how many bikes a target station is expected to need over the active forecast horizon.
- **Projected dock shortage:** how many docks a station is expected to lack over the same horizon.
- **Source protection:** whether a donor remains above a protected reserve after donating bikes.
- **Travel distance and travel time:** practicality of executing the move.
- **Traffic delay:** additional corridor friction due to 511NY events.
- **Selected plan size:** whether the optimizer chooses monitor, one move, or multiple moves.
- **Objective value / marginal next move value:** whether extra steps still create meaningful operational benefit.

These KPIs are visible to the backend, and several of them are surfaced in the UI and Neo4j trace.

### 1.4 Constraints and Operating Assumptions

The current system makes the following operating assumptions:

- The decision horizon is short-term and time-aware rather than full-day dispatch planning.
- Live station information comes from Citi Bike GBFS and is treated as the current ground truth snapshot.
- The forecasting model is zone-based with station adjustment, not a separate station-native model per station.
- Traffic is modeled as event-based corridor friction, not exact road routing.
- The optimizer chooses a compact move portfolio, not a full vehicle routing schedule.
- Vehicle or move-size constraints are only enforced when they are explicitly supplied in a prompt or scenario constraint.
- The plan-size ceiling is operational, but the number of selected steps is not forced unless the user explicitly asks for one move.

These assumptions keep the project realistic enough for operational reasoning while remaining implementable within the course scope.

## 2. Methodology

The project uses a multi-stage workflow that combines live ingestion, forecasting, graph modeling, optimization, and explanation. This section describes how those components work and how they interact.

### 2.1 System Architecture

The application has two entry paths that share one common planning core.

**A. Prompt-driven path (`POST /decide`)**

This path is used when an operator asks a question such as:

`"Look over the system and tell me where we should focus right now."`

The prompt path executes:

`Prompt -> Intent parsing -> Live context -> Forecasting -> Neo4j sync -> Graph candidate query -> Scoring -> MILP optimization -> Explanation -> Trace persistence`

This route is the most useful for report-style inspection because it produces a full decision object and a complete Neo4j trace.

**B. Recommended Moves feed (`GET /recommended-moves`)**

This path does not require a prompt. It behaves like an hourly network scan:

`Timer refresh -> Live context -> Forecasting -> Neo4j sync/query -> Scoring -> MILP optimization -> Feed explanation`

This route powers the operator-facing Recommended Moves tab.

The two paths differ in how they begin and how much they persist, but they share the same planning core. That shared core is the key architectural idea of the project.

### 2.2 Live Data Collection and Feature Construction

The system builds its live operating state from four data inputs:

1. **Citi Bike GBFS**
   - `station_information.json`
   - `station_status.json`
2. **National Weather Service**
3. **511NY traffic events** when a developer key is configured
4. **New York local time context**

For each station, the backend computes:

- `bike_fill_ratio = bikes / capacity`
- `dock_fill_ratio = docks / capacity`
- `bike_deficit = max(round(0.35 * capacity) - bikes, 0)`
- `bike_surplus = max(bikes - round(0.55 * capacity), 0)`
- `dock_deficit = max(round(0.30 * capacity) - docks, 0)`

These derived variables turn raw feed data into operational signals. A station with low raw bike count is not necessarily problematic if its capacity is also low. Conversely, a large-capacity station with many empty docks may still be under bike pressure. Using ratios and threshold-derived deficits makes the state representation more operationally meaningful.

The backend also infers a coarse operating zone from latitude, longitude, and station name. The main zones used by the forecasting and dashboard layers are:

- Lower Manhattan
- Midtown / Manhattan Core
- Brooklyn Core
- Queens / LIC
- Upper Manhattan / Bronx

Weather is translated into a disruption level, and traffic events are converted into corridor delay and impact estimates. The live state therefore becomes more than a raw station table; it becomes a structured mobility context.

### 2.3 Demand Forecasting

The forecasting layer is implemented in `services/demand_model.py` and uses a LightGBM regressor pair.

Let:

- `z` denote an operating zone
- `t` denote the current New York local time bucket
- `phi(z, t)` denote the feature vector for zone and time context

The model learns two functions:

- `P_z(t) = f_pickup(phi(z, t))`
- `R_z(t) = f_return(phi(z, t))`

where:

- `P_z(t)` is the predicted pickup pressure in zone `z`
- `R_z(t)` is the predicted return pressure in zone `z`

The feature vector includes:

- zone identity
- hour of day
- weekday index
- weekend indicator
- morning/evening/midday/late-evening/overnight flags
- cyclical hour features (`hour_sin`, `hour_cos`)

The trained model bundle is stored in `models/citibike_demand_lgbm.joblib`.

#### 2.3.1 Zone model plus station adjustment

The forecasting model is trained at the zone level rather than fully at the station level. This is a deliberate design decision. A pure station-native model would require a larger and more carefully engineered training pipeline, while the zone-level model already captures strong temporal structure and can still support station-level decisions when paired with an adjustment layer.

If station `i` belongs to zone `z(i)`, the system computes a station adjustment factor `a_i` based on:

- station capacity relative to zone-average capacity
- reliability score
- live service-state stress

Using the implemented code structure, expected near-term pickups and returns are approximated as:

- `E[pickups_i] = cap_i * P_{z(i)}(t) * 0.12 * a_i * (H / 90)`
- `E[returns_i] = cap_i * R_{z(i)}(t) * 0.11 * a_i * (H / 90)`

where:

- `cap_i` is station capacity
- `H` is the active forecast horizon in minutes

The projected station state becomes:

- `b_i^proj = max(b_i^live - E[pickups_i] + E[returns_i], 0)`
- `d_i^proj = max(d_i^live + E[pickups_i] - E[returns_i], 0)`

Projected shortage variables are then computed as:

- `short_i^bike = max(0.22 * cap_i - b_i^proj, 0)`
- `short_i^dock = max(0.18 * cap_i - d_i^proj, 0)`

This is the critical connection between forecasting and decision-making. The forecast is not only visualized for the user. It becomes a numerical input to source protection, target prioritization, candidate scoring, and optimizer stopping.

#### 2.3.2 Adaptive horizon

The system uses a 90-minute forecast horizon during most operating periods and a 240-minute horizon during overnight low-demand periods. This matters because a quiet overnight 90-minute slice can be misleadingly flat. Expanding the horizon reduces overreaction and gives the planner a more useful preview of where imbalance is developing.

### 2.4 Neo4j Context Graph

Neo4j is used as both a working context layer and a decision-memory layer.

Before a recommendation is made, the system writes live context into the graph:

- stations
- zones
- network snapshot
- weather snapshot
- traffic snapshot and traffic events
- time context
- station forecasts
- parsed request intent when the prompt path is active

The graph is then queried to generate plausible donor-target candidate pairs. This is important. Neo4j is not only a logging system after the fact. It is part of the live decision loop.

After a prompt-driven decision is made, the graph stores:

- the decision
- move options
- selected plan
- plan steps
- parsed intent
- priority profile
- scenario constraints
- optimization run
- binding constraints
- marginal stopping decision

Another design choice that matters academically is readability. Nodes are written with `name`, `title`, and `summary` fields so that Neo4j Browser presents a graph a human can inspect rather than a graph of anonymous IDs and weight values.

### 2.5 Candidate Generation and Scoring

Once the live state and forecasts exist in Neo4j, the backend queries the graph for plausible source-target pairs. These graph-derived candidates are then scored in Python.

At a high level, each candidate move `i` receives a value estimate of the form:

- `score_i = relief_i + forecast_i + practicality_i - distance_i - traffic_i - complexity_i`

The implementation does not store this as one symbolic closed-form expression because several terms are assembled through intermediate feasibility checks and operational rules. However, the meaning is clear:

- **relief terms** reward moves that reduce severe shortage or dock pressure
- **forecast terms** reward moves that protect stations likely to deteriorate over the active horizon
- **practicality terms** reward moves that stay local and operationally sensible
- **distance and traffic terms** penalize costly execution
- **complexity terms** discourage unnecessary extra steps

The output of this stage is an optimizer-ready candidate list with:

- desired move size
- feasible upper bound
- minimum useful move size
- per-bike unit value

### 2.6 MILP Optimization Model

The project uses a mixed-integer linear program solved with `scipy.optimize.milp`.

Let:

- `I` be the set of feasible candidate moves
- `K = {1, ..., K_max}` be the set of plan slots
- `G` be the set of donor stations
- `T` be the set of target stations

Parameters:

- `v_i` = per-bike value of candidate move `i`
- `U_i` = maximum feasible bikes on move `i`
- `L_i` = minimum useful bikes on move `i` if selected
- `c_k` = complexity penalty for using slot `k`
- `A_g` = maximum bikes donor station `g` can safely give
- `B_t` = maximum bikes target station `t` can safely absorb

Decision variables:

- `x_i` = integer number of bikes moved on candidate `i`
- `y_{i,k}` = binary variable equal to 1 if move `i` occupies slot `k`

The model solves:

`min  sum_(i in I) (-v_i * x_i) + sum_(i in I) sum_(k in K) c_k * y_{i,k}`

Equivalently, it maximizes total operational value minus plan-complexity cost.

#### 2.6.1 Core constraints

**Selection consistency**

- `x_i <= U_i * sum_k y_{i,k}`
- `x_i >= L_i * sum_k y_{i,k}`
- `sum_k y_{i,k} <= 1`

These ensure that a move only carries bikes if it is selected, and that selected moves carry at least a useful amount of bikes.

**Source reserve**

For each donor station `g`:

- `sum_(i from g) x_i <= A_g`

This protects donor stations from being overdrawn.

**Target absorption**

For each target station `t`:

- `sum_(i to t) x_i <= B_t`

This prevents moves that a target station cannot absorb safely.

**At most one move per target**

For each target station `t`:

- `sum_(i to t) sum_k y_{i,k} <= 1`

This prevents redundant overlapping moves toward the same target.

**Optional source reuse restriction**

When requested:

- `sum_(i from g) sum_k y_{i,k} <= 1`

This is activated when the parsed request or scenario constraints require avoiding repeated use of the same donor.

**Contiguous slot usage**

For `k = 1, ..., K_max - 1`:

- `sum_i y_{i,k+1} <= sum_i y_{i,k}`

This ensures that if slot 2 is used, slot 1 is already used, preventing disjoint empty steps.

**At most one move per slot**

For each slot `k`:

- `sum_i y_{i,k} <= 1`

This means a selected plan is a sequence of concrete steps rather than a bag of simultaneous moves.

#### 2.6.2 Why the optimizer is meaningful

The important point is not only that a MILP exists, but that it solves the correct decision shape. The planner is not choosing a single best edge independently. It is choosing a **portfolio of compatible moves** under donor and target coupling constraints. This is exactly why optimization is more appropriate here than a pure ranked list.

The slot-cost term also matters. It gives the optimizer a reason to stop naturally when additional steps no longer justify their complexity. This is how the system decides whether the right answer is zero moves, one move, or several moves.

#### 2.6.3 Sequential feasibility pass and fallback

After the MILP returns a solution, the backend performs a sequential feasibility pass. Residual station state is updated after each chosen step, and the selected plan is checked again as an actual sequence. This is useful because a plan that is feasible in aggregate may become weaker once earlier steps consume donor or target capacity.

If the MILP solver fails or returns an unusable result, the backend falls back to a smaller deterministic search planner. This improves robustness for live demo operation.

### 2.7 LLM and Explanation Layer

The LLM is used deliberately and narrowly.

**At the start of the prompt path**

The model parses the operator's natural-language request into structured intent. This can include:

- request type
- whether a ranked plan is desired
- whether same-zone moves are preferred
- whether source reuse should be avoided
- whether a move-size cap exists

**At the end of the decision path**

The model explains the already selected plan and the supporting context.

**In the Recommended Moves feed**

Qwen produces a short side-panel explanation called **Mr. Know It All**, which explains why the current live shortlist matters and why the optimizer stopped where it did.

This design avoids using the LLM as an opaque decision engine. The LLM interprets and explains; the deterministic middle layers decide.

## 3. Results and Analysis

Unlike a static benchmark project, this DSS runs on live data, so exact station names and plan scores change over time. For that reason, the most defensible evaluation is structural and operational rather than tied to one frozen output table. This section therefore evaluates what the implemented system demonstrably does and why that matters.

### 3.1 What the System Currently Demonstrates

The implemented system can already do the following:

1. pull the live Citi Bike station snapshot
2. compute station-level service pressure features
3. build a New York-local time context
4. forecast short-horizon demand using LightGBM plus station adjustment
5. sync live state and forecast context into Neo4j
6. query graph-derived donor-target pairs
7. score those candidates using shortage, forecast, distance, traffic, and source-protection logic
8. choose monitor, one move, or a coordinated plan through MILP optimization
9. explain the result through a local Qwen model
10. persist a full prompt-driven decision trace into Neo4j

From an MSE 433 perspective, that is a strong integrated workflow. The project is not just a predictor, not just a dashboard, and not just a graph visualization. It is a full DSS pipeline.

### 3.2 Technical Interpretation of the Decision Logic

Several design features make the system technically stronger than a simple heuristic recommender.

**First, it is forecast-aware rather than snapshot-only.**  
A purely reactive system would move bikes based only on current stockout conditions. This project instead uses projected shortage and source protection over the active horizon. That means a station can be protected before it visibly fails, and a donor can be preserved if it is likely to drain soon.

**Second, it is graph-centered rather than table-centered.**  
The graph explicitly connects stations, zones, snapshots, forecasts, intent, rules, and plan steps. Neo4j is used to generate candidate move corridors before optimization, not just to store the answer.

**Third, it is portfolio-based rather than edge-based.**  
Ranking candidate moves is not enough because moves interact. Two individually strong moves may compete for the same donor or the same target. The MILP handles those couplings directly.

**Fourth, it is explainable.**  
The project stores the optimizer rationale, marginal next-move value, binding constraints, and stopping factors. That is a meaningful improvement over a black-box recommendation that simply outputs one corridor.

### 3.3 Depth Relative to Simpler Baselines

A simpler project could have taken one of several easier routes:

- rule-based only: recommend the nearest surplus station to the biggest shortage
- ML only: forecast demand without a prescriptive planning layer
- graph only: visualize station relationships without optimization
- LLM only: ask a model to pick a move from text and context

This project is stronger than those baselines because it integrates all of the relevant layers in sequence. The recommendation is not just descriptive, predictive, or generative. It is prescriptive.

### 3.4 Validation and Reproducibility

The strongest reproducible outputs are:

- the application workflow
- the live figure types
- the graph trace structure
- the forecasting logic
- the optimization logic

The weakest reproducible element is exact station-specific output, because the app uses live Citi Bike, weather, and traffic data. This is not a flaw, but it should be stated clearly. In a professor-facing report, reproducibility claims should be made at the systems level, not at the level of one exact live recommendation.

If this project were extended beyond the course, the next validation step would be an offline historical backtest comparing:

- snapshot-only heuristic
- forecast-aware heuristic
- MILP portfolio planner

using service-level outcomes such as avoided stockouts, avoided dock-outs, and travel cost.

## 4. Recommendations and Implementation

### 4.1 Operational Recommendations

The project supports three classes of operational recommendation:

**Monitor**

If no candidate portfolio clears the optimizer's threshold, the correct recommendation is to do nothing. This matters because many live dashboards over-prescribe action.

**Single high-value move**

If one corridor dominates after considering shortage relief, source reserve, and traffic cost, the system recommends one move and records why further moves were not justified.

**Coordinated plan**

If multiple corridors provide meaningful marginal value without conflicting with donor and target constraints, the system returns a multi-step plan.

From an implementation perspective, the most practical recommendation for a mobility team is to use the Recommended Moves feed as the hourly scanning surface and the prompt path when a planner wants a deeper one-off decision trace.

### 4.2 Implementation Guidance

The current system is best deployed as a planning aid rather than an autonomous execution engine.

A practical workflow is:

1. monitor the live Control Room map for network pressure
2. use the Recommended Moves tab to see the current highest-value plan and shortlist
3. read Mr. Know It All for a quick explanation of why the plan stopped where it did
4. use the prompt path when a planner wants a more explicit scenario-driven recommendation
5. inspect the resulting Neo4j trace for auditability

This division of labor is useful because the system can stay conversational and readable at the UI layer while remaining disciplined and auditable at the backend layer.

### 4.3 Stakeholder Impact

The project is designed for operators, not only for technical users. Its likely practical value is:

- earlier identification of bike-short stations
- better protection of donor stations
- fewer wasteful low-value moves
- more explainable operational decisions
- a reusable graph trace for post-hoc inspection and demonstration

I intentionally avoid claiming a quantified cost reduction or service-level improvement because that would require a historical evaluation study that is not yet part of the implemented prototype.

## 5. Limitations and Future Work

The main limitations are as follows:

- The LightGBM layer is zone-level with station adjustment, not fully station-native.
- Traffic is modeled using event-based corridor penalties rather than exact travel-time routing.
- The optimization model selects move portfolios but does not solve full fleet routing or dispatch sequencing.
- Similar-decision retrieval is simpler than a full semantic retrieval system.
- Empirical validation is weaker than the architecture and modeling work.

These limitations point directly to future work:

- train a station-native forecast model from raw trip history
- incorporate richer travel-time and route data
- extend the MILP into a vehicle-routing or fleet-assignment model
- run a historical benchmark comparing against simpler baselines
- expand Neo4j retrieval with semantic or hybrid graph-plus-vector memory

## 6. Course Integration and Knowledge Applied

This project also reflects knowledge built across multiple Management Engineering courses rather than coming from a single technical area.

The strongest connection is to **MSE 436 Decision Support Systems**, because the project is fundamentally a DSS: it observes a live operating environment, transforms that context into structured decision inputs, produces a recommendation, and explains the result in a way that a human operator can inspect. That course influence is visible in the overall architecture, the separation between analysis and action, and the emphasis on decision traceability rather than black-box output.

The optimization layer draws most directly from **MSE 332 Fundamentals of Optimization** and **MSCI 331 Intro Optimization**. Those courses show up in how the rebalance problem was framed as a constrained decision model rather than a simple ranking problem. The use of a mixed-integer formulation, decision variables, feasibility constraints, and natural plan-size selection all reflect that optimization background.

The forecasting layer is most clearly connected to **MSE 546 Advanced Machine Learning** and **MSCI 446 Introduction to Machine Learning**. Those courses contributed to the project's predictive modeling logic, feature construction, model choice, and the idea that forecasts should feed a downstream prescriptive layer rather than exist as standalone outputs. Even though the current forecaster is intentionally lightweight, the way it is integrated into the decision loop reflects machine learning knowledge applied in an operations context.

The graph and backend data model connect strongly to **MSCI 245 Databases & Software Design**. That course influence appears in the Neo4j schema design, the way stations, zones, forecasts, plans, and constraints are related, and the effort to make the stored graph human-readable and queryable rather than just a persistence layer. The broader application structure also reflects **MSCI 342 Principles of Software Engineering**, especially in the separation of concerns across API, services, forecasting, graph logic, and UI.

The operator-facing dashboard and explanation layer also connect well to **MSE 543 Analytics & User Experience** and **MSE 343 Human-Computer Interaction**. The project is not only trying to compute a good answer; it is also trying to communicate that answer clearly through the Streamlit interface, the Recommended Moves feed, the Neo4j trace view, and the "Mr. Know It All" explanation panel.

Finally, the project is also informed by **MSE 452 Decision Making Under Uncertainty**, **MSCI 431 Stochastic Models & Methods**, and even **MSE 434 Supply Chain Management**. The rebalance problem is inherently uncertain, time-varying, and logistical. In that sense, the project can be viewed as a short-horizon urban resource-allocation problem where uncertain demand, constrained movement, and operational tradeoffs all matter simultaneously.

Overall, this project is best understood as an integration of decision support systems, optimization, machine learning, databases, software design, and user-facing analytics. That cross-course integration is one of the main reasons it fits well within the goals of MSE 433.

## 7. Conclusion

This project demonstrates how a bike-share rebalancing problem can be framed as a real decision support system rather than as a single prediction task or a chatbot demo. By combining live Citi Bike data, time-aware LightGBM forecasting, a Neo4j context graph, graph-derived candidate generation, mixed-integer optimization, and a local Qwen explanation layer, the system produces recommendations that are operationally meaningful and structurally explainable.

The strongest contribution is not any single component in isolation. It is the way the components interact. The forecast informs the graph, the graph informs candidate generation, the scoring layer informs the optimizer, the optimizer determines natural plan size, and the LLM explains the result without directly making the operational decision. That architecture is what makes the project appropriate for MSE 433: it demonstrates analytics, decision modeling, systems integration, and human-facing explanation inside one coherent workflow.

## Appendix A: Main Implementation Files

- `app.py`
- `streamlit_app.py`
- `Config/llm.py`
- `services/orchestration.py`
- `services/demand_model.py`
- `services/mobility_data.py`
- `services/graph.py`
- `scripts/train_demand_model.py`

## Appendix B: Suggested Figures for Submission

1. System architecture figure showing prompt path and Recommended Moves feed merging into the shared planning core
2. Recommended Moves figure showing the highest-value plan, worthwhile alternatives, Mr. Know It All, and the live move map
3. Neo4j trace figure showing one decision subgraph with intent, forecasts, optimizer trace, and selected plan
4. Forecast figure showing zone demand preview or station demand outlook

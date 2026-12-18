# CONDUCTOR — backend (`backend/`)

FastAPI service that exposes the power-system analysis engines as HTTP tools.
The [LLM agent](../llm_agent/) is the primary client: it calls these endpoints,
and the chat app renders the results. The backend holds the network and its
time-series in memory and runs pandapower / Pyomo+IPOPT under the hood.

> See the [root README](../README.md) for setup.
> `./start.sh` (project root) launches this service on `http://localhost:8000`
> (interactive API docs at `/docs`).

## Layout

```
backend/
├── main_backend.py          ← FastAPI app wiring + study orchestration
├── state.py                 ← Typed AppState, re-entrant RWLock, StudyContext, cooperative cancellation
├── schemas.py               ← All Pydantic request models (shared by routers & neutral tool schemas)
├── routers/                 ← Modular synchronous FastAPI APIRouters (9 domain modules)
│   ├── network_cim.py       ←   network upload/reset/topology/resolve, CIM layer, data series & synthetic
│   ├── settings.py          ←   scenarios, assumptions, generators, costs, names, progress & cancel
│   ├── rsa.py               ←   RSA, conditions, scans, worst-case, scenarios, element timeseries
│   ├── contingency.py       ←   single N-1, full N-1 sweep, post-contingency OPF
│   ├── flexibility.py       ←   OPF, hold/plan/security-over-time, PQ envelope, hosting capacity
│   ├── robust.py            ←   probabilistic RSA, robust OPF, historical risk
│   ├── kpis.py              ←   KPI evaluation & KPIs over time
│   ├── investigation.py     ←   attribution, Shapley investigate, prevention, look-ahead
│   └── proposals.py         ←   what-if proposal edits, diff, comparison, discard
├── timeseries_store.py      ← Dense 2D NumPy matrix store for measurements & forecasts
├── cim_utils.py             ← Shared CIM UUIDv5 namespaces & XML/text helpers
├── rsa_engine.py            ← Real-time security assessment (power flow + limits; a 1e-6 float tolerance)
├── ca_engine.py             ← Contingency assessment (single outage)
├── flex_engine.py           ← Pyomo + IPOPT optimizer, unified OPF builder, Ybus helpers
├── flex_options.py          ← Several corrective dispatches (strategies), priced
├── scopf.py                 ← Security-constrained OPF: N-1 preventive / corrective options
│                              (load reduced after an outage when units are not enough)
├── kpis.py                  ← Key performance indicators: the schedule against a corrective action
├── element_names.py         ← One spelling of every bus/line/trafo name
├── load_gen_assignment.py   ← Maps measurement rows → pandapower loads/sgens
├── network_loader.py        ← Load networks, gen→sgen conversion, build Ybus
├── sandbox.py               ← Network proposals: edits, validation, profiles
├── synthetic_timeseries.py  ← Generate synthetic measurement + forecast series
├── pipeline_functions.py    ← Optional external time-series data client
└── network_profiles/        ← Bundled grid profiles (YAML): pglib_case30 (default), cigre_mv
```

The files other than `main_backend.py` and `routers/` are computation **engines**
and typed infrastructure (`state.py`, `schemas.py`, `timeseries_store.py`);
`routers/` exposes the HTTP routes cleanly as synchronous FastAPI endpoints
backed by `RWLock` (concurrent reads, exclusive writes) and `StudyContext`.
`element_names.py` is the exception: a leaf module both the endpoints and
`rsa_engine.py` import, so that a bus, line or transformer is named identically
wherever it is reported.

## Element names

Callers join results onto topology **by name** — the system map draws
`/api/network/topology` and colours it with `/api/grid/rsa` — so every endpoint
has to spell a name the same way. `element_names.py` is the single place that
decides:

```
Bus_3 -> Bus_6 [T0]                       no name of its own
T1 60/10 | Bus_3 -> Bus_6 [T0]            the same transformer, named
```

The endpoints and the index are appended even when the element is named,
because indices shift when a network is modified and two transformers between
the same pair of buses are ordinary. Nothing outside this module should build
an element name.

## The datastream map

`pipeline_functions.py` is an optional client for one specific utility's
time-series API. To fetch anything it needs to know that datastream `515613`
is transformer 1's loading at a particular substation — a table of several
hundred rows tying numeric ids to real substation names.

That table is **operational metadata about a real network**, and a literal
`dict` in the source is a literal dict in every clone, every fork and every
commit of this public repository. So it lives in a file instead:

| file | contents | in git? |
| --- | --- | --- |
| `datastream_map.local.json` | the real ids and substation names | **no** — gitignored |
| `datastream_map.example.json` | the same shape, invented ids and names | yes |

`_load_datastream_map()` takes the first of `$CONDUCTOR_DATASTREAM_MAP`, the
local file, then the example. A machine with the real file behaves exactly as
before; a fresh clone gets the synthetic one and every code path still runs.
Nothing else in the backend changes behaviour based on which is loaded.

Five sections, all optional:

```
datastreams       id   -> {substation, parameter}    used to label fetched rows
transformer_p_c   id   -> {substation, parameter}    the transformer P/C series
substations       NAME -> {parameter: id}            the same facts, keyed by name
public_ids        [id, ...]                          what /api/eddk/fetch requests
public_id_labels  id   -> display name               labels for the above
```

Two shapes carry the same facts because both are in use: some callers look up
by id, others by substation name.

**Adding a substation** means editing your local file, not the source. The
tests pin themselves to the example map, so they never depend on a real map
being present and pass identically on a machine that has none.

## Startup (`lifespan`)

Runs once when the server boots; all expensive loads happen here so requests
stay fast:

1. Load the saved **scenario** (`systems/scenario.json`, chosen in the app —
   see *Starting scenarios* below): a demo, or Resume — the last uploaded
   network, else the profile named by `GRID_PROFILE` (defaults to `pglib_case30`).
2. Load the network (MATPOWER `.m`, pandapower JSON/Excel, UCTE, or CGMES `.zip`).
3. Generate (or restore) the **measurement** and **forecast** time-series.
4. Apply the first operating point and run a seed power flow.
5. Build the Ybus / admittance database used by the optimizer (one power flow; an
   outage is that database without the outaged branch).

### Starting scenarios (`scenarios.py`)

| Scenario | Loads |
|---|---|
| `resume` | The last uploaded network and data (the "last uploaded" records). Only offered once something has been uploaded. |
| `ieee30` (default) | PGLib IEEE 30-bus (Alsac–Stott, `pglib_case30`) with its synthetic week, active power only (loads use the load power factor). Five dispatchable units with the case's own quadratic costs, loaded on voltage control (the profile's `unit_model`); the line from the external grid congests at the evening peaks (about 11 of 168 hours with a violation). The nominal operating point is included. |
| `smallgrid` | ENTSO-E's CGMES SmallGrid test model (`network_profiles/entsoe_smallgrid.yaml`; the model in `network_data/entsoe_smallgrid/`, © ENTSO-E, CC BY-SA 4.0 — see its NOTICE), loaded as CIM and kept whole: 118 nodes at 220/132/33 kV, 18 machines on the model's voltage set-points. A synthetic week in which the units follow the demand (`dispatched`) and the 220 kV corridor Olive–X9–Breed congests at the evening peaks, plus measured reactive demand and generation (`demo_reactive_csv`, fixed seed): per-substation pf 0.88–0.98, one leading substation, about 1 % of cells and three hours of one substation left empty so the data-quality report shows gaps. |
| `cigre_mv` | pandapower's CIGRE MV benchmark with all its distributed resources (`cigre_mv`, built by `pp.networks.create_cigre_network_mv(with_der="all")` — profile `source: pandapower` with `case_args`): a 110/20 kV substation, two radial feeders with three normally open ties, eight PV units, a wind turbine, CHP, fuel cells and two batteries, each typed by the network. Its synthetic week shapes each unit by the source the network states (`unit_shapes`: PV the sun, wind the wind, the others flat); its loads use the profile's power factor 0.97 (`load_power_factor`, the benchmark's own). The usual daily peak is 0.9 of the benchmark's peak loads: the feeder ends sag below 0.95 p.u. in about 9 of 168 hours, all at the evening peak. The what-if evaluation is written for it. |

A profile can carry `unit_model` — the starting model of named units (e.g.
`Gen_bus1: {control: voltage, vm_pu: 1.025}`), applied by `generators.apply`
before the network is recorded as loaded, so "reset to as loaded" returns to it.
MATPOWER cases are read by `network_loader.read_matpower`, which puts back as
generators the units pandapower makes static generators (those at load buses):
every unit is then converted, named and priced the same way.

`GET /api/assumptions` also returns `data_key`, which changes whenever other
measurements or forecasts are loaded (a hash of a few sums, so it survives a
restart); the app stamps each answer with it to tell when an answer was
computed on other data.

`GET /api/scenario` returns the current one and the options (Resume with what it
would load, and whether it is available); `POST /api/scenario {name}` loads one
and remembers it for the next start. Demos never read or write the "last
uploaded" records, so Resume stays as it was; an upload makes Resume current;
`reset_active` forgets the choice. Saved proposals and assumptions are kept **per
network** (`{"version": 2, "by_fingerprint": {...}}` in `proposals.json` /
`assumptions.json`; the older single-network format is still read), so switching
between a demo and your own network keeps each one's work.

## In-memory state (`app_data`)

A process-global singleton, populated at startup. Each request deep-copies the
network so concurrent requests don't interfere.

```python
app_data = {
    "timestamps": [],            # measurement ticks (the simulation clock runs here)
    "measurements": {},          # {timestamp -> DataFrame}
    "current_index": 0,          # clock cursor into `timestamps`
    "forecast_timestamps": [],   # forecast ticks (read-only look-ahead; no clock)
    "forecasts": {},             # {timestamp -> DataFrame}
    "measurements_source": "synthetic",  # or "uploaded"
    "forecasts_source": "synthetic",     # or "uploaded"
    "net": None,                 # pandapower network
    "db_full": None,             # intact-grid Ybus
    "grid_profile": {},          # metadata exposed via /api/grid_constants
    "proposals": {},             # network proposals {id -> edits, hash, summary}
}
```

## Network proposals (sandbox)

A proposal is the loaded network plus an ordered list of edits — `add_load`,
`add_generator`, `reinforce_line`, `upgrade_trafo` (a larger unit of the same
design: impedance falls in proportion, like units in parallel),
`add_bus_with_connection` (a new site joined to an existing bus by a line
copied from an existing line or a pandapower type), `add_bus_with_transformer`
(a new bus at another voltage behind a new transformer, step-down or step-up,
optionally at the far end of a new line; the unit copied from an existing one —
in per unit, resized with `sn_mva` — or a pandapower catalogue type, or given
explicitly: rating, vk/vkr, no-load losses, magnetising current, vector-group
shift, rated voltages, tap changer and position; up to 4 units in `parallel`,
one branch in the model), `add_shunt` (a capacitor bank or reactor, Mvar),
`set_in_service` (lines, transformers, loads, units, shunts, storage), and `set_parameter` — any setting of any existing element: the external grid's voltage set-point (`element_type: ext_grid`, `field: vm_pu`), a generator's set-point or limits, a transformer tap, a line rating or loading limit, a bus's voltage limits, a load's or unit's power (held at every tick instead of the measured value, via `sandbox.apply_overrides` in `_assign_tick`). Connection fields are refused there (use `move_element`); an unknown field is refused with the list of editable ones. `add_line` / `add_trafo` add a branch between two **existing** buses (same voltage for a line, different for a transformer, whose unit is given like `add_bus_with_transformer`'s). `move_element` reconnects a load, unit, shunt, storage or the external grid to another bus, or one end of a line; a measured load or unit keeps its own measurements (`sandbox.before_tick` puts it back on its measured bus for the assignment, `apply_overrides` moves it again). `scale` multiplies existing loads or units (by element, by bus, or `all`) at every tick, keeping their profile; `before_tick` restores the unscaled value first so a value the tick does not rewrite is never scaled twice. `include_proposal` (expanded by the endpoint, not stored) copies another proposal's edits in to build "A + B". `add_generator` takes the unit's model like the System tab:
`control` (`voltage` — a `gen` row holding `vm_pu`, Q within `q_min/q_max_mvar`;
`power_factor` — an `sgen` at `pf`, injecting or `absorbing`), `dispatchable`,
`p_min_mw`; `add_load` takes `leading`. **Missing decisions are questions, not
guesses:** an edit that lacks something essential (the unit's kind; how a
conventional unit is controlled; capacitor or reactor; a set-point clashing with
the bus's) raises `sandbox.EditQuestion`, which the endpoint returns as
`{"needs_operator": true, "question", "options"}` — nothing is stored. Every
default the tool fills in is returned as `assumed`. Edits stored before a field
existed replay with what they meant then (`sandbox.upgrade_stored`).
(`sandbox.py`). Edits only
append rows or change existing ones, so base indices are the same in every
proposal, and the base itself is never modified. Every analysis endpoint takes
`network` (`"base"`, the default, or a proposal id); `_net_for` / `_db_for`
materialise the proposal on first use and cache it with its own admittance
database. Proposals are shared by every browser tab and saved to
`systems/proposals.json` with a fingerprint of the base network's structure;
after a restart they are restored if the same network is loaded (and their
edits still apply). Uploading or resetting a network discards them.

Added elements are tagged `proposed` and follow their own profile, never the
measurements: loads `flat`, `follow_bus` (the bus's measured demand shape,
peaking at the load's size) or `shift` (on between two hours); generators
`dispatchable` (a set-point, redispatchable up to capacity) or `pv` / `wind`
(the dataset's measured production shape; the optimiser may curtail them but
not exceed it). A flat added load is a stated, fixed demand: load-stress factors and demand
uncertainty draws (probabilistic RSA, robust OPF, hosting capacity) leave it
unchanged (`_scale_loads`); a `follow_bus` load scales with the demand it
follows. `_assign_tick` applies the profiles after the measurements and
checks each added element injects what its edit says. A result computed on a
proposal carries a `network` block — its edits, and what each added element
injects at the tick. `GET /api/network/topology?network=<id>` returns a
proposal's topology, with the buses and lines its edits added marked `added`.

## Measurements vs forecasts

Two parallel series. **Measurements** are the historical actuals the simulation
clock advances through. **Forecasts** are a read-only look-ahead horizon for
planning. Analysis endpoints take a `data_source` field (`"measurements"` |
`"forecasts"`) and point-in-time endpoints take an optional `timestamp`; both are
resolved against the chosen series. On network upload, both series are generated
synthetically and persisted to `data_files/`; users can replace either with their
own CSV via `/api/data/upload`.

**Nominal operating point** (`data_source="nominal"`, `nominal.py`): the network's
own values as loaded — each load's P and Q, each generator's set-point — kept in
`app_data["nominal"]` before the first synthetic tick is written over them (at
every network load, uploads included). Point studies apply them per element and
exactly (a tick is spread per substation at a 0.95 power factor; nominal keeps the
case's own reactive power); it has no time, so a `timestamp` is refused and studies
over a time window (`_window_dataset`: worst case, scans, historical risk, forecast
KPIs, data series, comparison over time) refuse it with the reason. Elements added
by a proposal sit at their design value there. The snapshot at nominal adds a
`nominal` block: totals, and how the measurement and forecast series relate to it
per substation. Missing values in the file (NaN, the −9999 marker) make it
unavailable — the timeline's `nominal` block says why.

**Measured reactive power** (`data_quality.py`): an uploaded CSV may add
`consumption_mvar` (reactive demand; positive draws) and `production_mvar`
(reactive generation, same sign as `production_mw`). When present they are always
used — loads take the measured Q, split over a substation's loads like its P;
fixed-power-factor / fixed-Q units at a measured bus take the measured Q, split
by capacity and protected from their own model (`_q_from_meas`); a bus with a
voltage-controlled unit is left to that unit — and the load power factor only
fills cells left empty (a missing value is never read as 0; a −9999 marker is
missing). Missing **active** power (an empty cell or a marker) is interpolated in
time per substation (nearest value at the ends; a substation with none is 0) and
reported. `POST /api/generators/follow_measured` switches the voltage-controlled
units at given substations to fixed Q (their median measured Q where data are
missing), so they follow the measured reactive generation. Every parse keeps notes, and `GET /api/data/quality` (also in the upload
response) reports coverage, empty columns, power factors below 0.7, leading
loads, reactive demand without load, values that look like kvar, all-zero
columns, interpolated or absent active power, missing-value markers, and measured
generation at voltage-controlled units. Results
state the share of load whose Q was measured (`load_power_factor.
measured_reactive_power`); the timeline, the assumptions and the grid constants
say whether each dataset carries reactive power; the data series include it.

**Load power factor** (reactive power of measured loads): where the series carry
active power only, each measured load gets Q = P·tan(acos pf), lagging.
`lg.DEFAULT_LOAD_POWER_FACTOR` = 0.95 is the default of a session setting
(`GET/POST /api/assumptions`, saved for that network in
`systems/assumptions.json` like the proposals, reset when the network changes);
any study can override it for itself with `load_power_factor` (every request
model takes it, via `_NetworkLimitsMixin`). The study running in a thread carries
its value (`_study`, set where `_off_event_loop` starts it), so every tick
assignment uses it, and every result that assigned a tick carries a
`load_power_factor` block (value, and source: default / session setting / this
study). The nominal point uses none. Measured generation on the
measured-substation path (a network loaded without a `gen` table) uses
`MEASURED_GENERATION_POWER_FACTOR` = 0.99 (the code comment said 0.95); the
generic path keeps each unit's own Q. The robust OPF takes
`opf_min_power_factor` like the other OPFs (it hardcoded 0.95).

**Generator models** (`generators.py`, `GET/POST /api/generators`): each unit's
*control* — `voltage` (a `gen` row: holds `vm_pu`, Q free within its limits) or
`power_factor` (an `sgen` row: fixed pf, injecting or absorbing; Q set for each
tick's P by `generators.set_reactive`) — and whether it is *dispatchable*
(`controllable`; the OPFs pin a unit that is not, `flex_engine._fixed_output_units`).
A model is a set of differences from the network as loaded (`app_data["net_loaded"]`),
always applied to it, so it can be changed and reset freely; changing it rebuilds
the base, the capacities and the admittances, re-checks the proposals (those that
no longer apply are dropped and reported) and is saved with the load power factor
in `systems/assumptions.json`, keyed to the network as loaded (restored before the
proposals at startup). Defaults reproduce the previous behaviour: generators with
active power at pf 1.0 (Q = 0), condensers on voltage control — unless the profile's
`unit_model` says otherwise (the IEEE 30 demo loads its units on voltage control). A
unit moved between tables takes its case cost row with it. `gen_to_sgen` keeps
a converted unit's set-point and reactive limits on its row (`orig_*`) so it can go
back to voltage control. In the OPF every voltage-controlled unit keeps its own Q
limits (they used to get the power-factor cone whenever they had active power).
Networks loaded without a `gen` table (measured substations, rebuilt every tick)
are not editable.

**Unit costs** (`costs.py`, `GET/POST /api/costs`): per unit and external grid,
the production cost c0 + c1·P + c2·P² (`cost_eur_per_h`, `cost_eur_per_mwh`,
`cost_eur_per_mw2h`; the grid's c1 is the import price), the redispatch costs
`up_eur_per_mwh` / `down_eur_per_mwh`, a reactive price per unit
(`q_eur_per_mvarh`, symmetric: injecting or absorbing) and, for the external grid
only, the TSO–DSO reactive charge — exchange within `q_band_tan_phi`
(|Q| ≤ tan φ·|P|) free, `q_penalty_eur_per_mvarh` beyond it (synthetic 3 €/Mvarh,
tan φ 0.4, 10 €/Mvarh). Defaults come from the case's `poly_cost`
(a MATPOWER/PGLib `gencost`), else a documented synthetic rule (`costs.RULE`);
redispatch costs are synthetic until changed. Every figure carries its source
(`case` / `synthetic` / `operator`). The operator's changes are a difference from
the defaults, saved with the other assumptions. Read from the network as loaded,
keyed by unit name. `gen_to_sgen` now moves a converted unit's `poly_cost` row with
it and renumbers the generators kept (before, case14's 23.27 €/MWh sat on the
bus-2 condenser). The costs price the flexibility options (below); the default
corrective dispatch does not use them.

**Flexibility options** (`flex_options.py`, `POST /api/flexibility/optimize` with
`options: true`): instead of the one least-disturbance dispatch, several, each the
solution of a strategy on a copy of the same capped OPF model — least disturbance
(the default objective), cheapest (cost of the action at the cost table's prices),
fewest units changing active power, without the unit that moves most, least
import (then least disturbance under that import), most headroom (the lowest
highest branch loading: an epigraph variable over every branch's current², then
least disturbance). Every option meets the same
limits and is scored the same way: units called, MW and Mvar moved, import, cost
of the action against the schedule (doing nothing costs 0; less import is a
saving) and its gap to the cheapest, voltages and the most loaded branch.
`select` drops duplicates and options no better than another on any count (least
disturbance always stays), at most five — beyond that, the option closest to another
shown goes (never least disturbance or cheapest); the response says why each strategy
not shown was not shown — and an option that is best of all on some count is never the
one capped. Units called count *instructions* (`Option.instructions`): a change of
active power, of the voltage set-point of a unit that holds one (the OPF's bus voltage
against the schedule's), or of the reactive output of one that does not; fewest units
and without-unit give the other units no instruction at all (`keep_setpoints`).
Every option carries `power_flow_check` (`_power_flow_check`): its dispatch applied
to the network — active power, voltage set-points of units that hold one, reactive
output of the others — and solved by pandapower's AC power flow, independently of
the OPF model: voltages, loadings (against 100 % of the ratings), import, units'
reactive limits, `confirmed` and the first violations.
Each options set is kept in memory (`_remember_options`, last 20; cleared when another
network is loaded) under `set_id`, each option under `ref` (`S2:cheapest`).
`POST /api/contingency/simulate_all` with `option` resolves it (`_resolve_option`:
refused if unknown, or if the unit models, names or load power factor changed since),
rebuilds its moment, network and load level (refused if the request names others),
applies its outage if it had one, then its dispatch (`_apply_option_dispatch`), and
sweeps every outage: N-1 of the option, or N-1-1 after its outage; the result echoes
`option`.
`near_optimal: true` (with `options`) returns instead the cheapest option and up to five
near-optimal alternatives (`generate_near_optimal`, MGA): a pool, every member the same
capped OPF with `add_cost` bounded by `near_optimal_budget` (`near_optimal_pct` above the
cheapest, default 10, with a 1 €/h floor), filled by `near_optimal_methods` (default all):
`hsj` (Hop-Skip-Jump: |ΔP| weighted `USED_WEIGHT` on units earlier ones moved), `unit_ranges`
(each unit minimised and maximised — also every unit's `near_optimal_ranges`), `objectives`
(fewest units, least import, most headroom, least disturbance within the budget), `random`
(seeded directions). The shown ones (`near_optimal_count`) are picked farthest-first by MW
distance, at least `DIVERSE_MW` apart; each reports `found_by` (also in `how`) and
`avoids` / `adds` against the cheapest, and the result its `budget_eur_per_h`.

**Demand response and load relief** (`load_flex` in `flex_engine.optimization_model_base`):
per load, `Pdr` (up to its demand response, `dr_share_pct` of its demand now) and `Pshed`
(the rest), entering the power balance at the load's power factor — built fixed at 0, so the
default dispatch never touches a load (the same dispatch to 1e-13 MW). Prices are per load in
the cost table (`costs.load_table`; `GET /api/costs` → `loads`; synthetic 10 %, 150 €/MWh,
relief 3,000 €/MWh; changed by load name or its bus). `flex_options.free_loads` frees them:
the `demand_response` strategy (cheapest with demand response at its price; offered only when
it uses any) and `last_resort` — when unit redispatch has no feasible dispatch (the engine's
fold 2, or the capped re-solve), `_with_last_resort` re-solves a clone (`fe._restart`, the cap
via `_cap_exchange`): least load reduction first (relief weighted `RELIEF_WEIGHT` × demand
response), then least disturbance keeping it, and the cheapest with loads at their prices.
Asked for options, the answer is that set (`set: "last_resort"`, `redispatch_alone`);
otherwise the failure carries it as `last_resort`. Options with loads carry `load_actions`
(load, bus, MW of each) and `_apply_option_dispatch` reduces the loads too, so their power-flow
check and N-1 screen include it. `_switching_remedies` screens single branch openings by AC
power flow (islanding skipped; kept when they clear a violation or relieve ≥ 10 % of the
excess) — for a failed dispatch, and per outage an N-1 study cannot secure. In the N-1 study,
corrective post-outage blocks may reduce load (`n1_load_reduction`, default on; scopf
`DR_WEIGHT` / `RELIEF_WEIGHT`), the plan lists `loads`.

**Carrying an option forward**: `option` on `/api/grid/rsa`, `/api/contingency/simulate`
and `/simulate_all` applies an option (`_option_context`: its network, data and load level;
its moment or a later one, `held`; earlier refused) via `_apply_stored_option` — at a later
moment only its instructions (`Option.instructions`), every other unit on its schedule;
`from_option` on `/api/flexibility/optimize` starts from it (its held set-points become the
schedule; an option after an outage is refused there); `POST /api/flexibility/hold` holds it
over `hours` (every tick, at most 49; with `n1`, the N-1 screen at each, at most 13), with
`holds_until` and `first_failure`. Results echo `option` / `from_option`. Studies that do not
apply an option (attribution, network comparison) refuse it (422). Option sets are saved
beside the proposals (`option_sets.json`, per network fingerprint) and restored on load.

**Over a window** (`_window`: `start`, `end` or `hours`, at most `moments`, evenly spaced):
`POST /api/flexibility/plan` builds one engine model per moment, frees the units, caps the
exchange, and solves them together — `objective` least disturbance or cheapest, plus
`steadiness` × an L1 cost on each change of a unit's redispatch from one moment to the next
(the first from the schedule too), optionally `ramp_pct_per_h`; it reports the plan and each
moment solved alone (`instructions_issued`, MWh moved, € of action), each step checked by a
power flow. `POST /api/flexibility/security_over_time` runs the flexibility study with `n1`
at each moment (the same as asking at it) and reports, per moment, the schedule's N-1 screen,
the cheapest and the N-1 secure options (cost, screen, secured), `security_cost_eur_per_h`
and totals weighted by the time each moment stands for. Its moments run in parallel worker
processes (`_run_moments`: forked, so each starts with the network, data and settings as they
are; at most 4 and one less than the cores; `CONDUCTOR_STUDY_WORKERS` caps it, 1 runs them in
turn, as on Windows where processes cannot be forked). A worker runs the study function itself
(`_run_coroutine` on `optimise_flexibility.__wrapped__`: the endpoints never suspend), saves
nothing, and returns its row with the option sets it created, which the parent keeps under
fresh ids (`_adopt_option_sets`, refs rewritten). With `progress_id` the run reports how far it
has got (`GET /api/progress/{id}`, no lock taken); the agent's tool polls it and the app's
status line updates. Lock-free cancellation endpoints (`POST /api/progress/{id}/cancel` and
`POST /api/progress/cancel_active`) signal the active `StudyContext.cancel_event` so
in-flight multi-moment, N-1, or Monte Carlo studies stop cooperatively (returning HTTP 499).
status line shows it. The backend sets `OMP_NUM_THREADS` and its kin to 1 unless already set:
IPOPT inherits them, and on these networks multithreaded linear algebra only adds overhead
(a 9-moment study: 78 s → 52 s in turn, 16 s with 4 workers).

**Key performance indicators** (`kpis.py`, `POST /api/kpi/evaluate`, `POST /api/kpi/over_time`)
compare two states of one moment, each by AC power flow (`_kpi_state`: violations, voltage margin,
loading headroom, N-1 screen, dispatch): the schedule, and the schedule with a corrective action —
the cheapest the options study finds at that moment, or `option` (its instructions held at a later
moment). The options study hands the KPI study the model it solved (`_FLEX_MODEL_SINK`), on which
`fo.least_moved_mw` finds the fewest MW of redispatch that clear the violations (an L1 minimum)
and `fo.deliverable` how far the units can move within every limit, each alone and all together.
KPI-1/2/3 keep the project notebook's names with their flaws fixed (`kpis.py` says how). A window
runs `_kpi_moment` through `_run_moments`; its result describes each indicator once and gives each
moment's values as `[as scheduled, with the action]`. A moment that cannot be studied is a row with
its reason — unknown, never zero.
`hold_units` keeps named units at their schedule (pinned through `fixed_setpoints` at
their MW at that moment) in the one dispatch and in every option — in options their
set-points too — and every result echoes `held_units`; an unknown unit is refused by name. When the schedule already meets the limits the answer is
`no_action_needed`, not a menu. `add_cost` builds the cost as a Pyomo expression
and `action_cost` evaluates it on a solution, so a near-optimal search (cost ≤
(1+ε)·cheapest) can reuse both.

**Branch caps** (`branch_limits: {"L30": 80}` on `/api/flexibility/optimize` and
`/api/contingency/optimize`): `_branch_caps` resolves each name (tag, buses or full
name, `_branch_index`; unknown refused with examples; 10–100 %) to the engine's
`branch_limits` (`flex_engine.optimization_model_base`: the current limit of those
branches is the cap instead of `current_safety_margin`), so the one dispatch and
every option respect it; the power-flow check holds each option to it too, and
results echo `branch_limits` by full name.

**N-1 security study** (`n1: "preventive" | "corrective" | "both"`, `scopf.py`,
`_n1_study`): options that also stay within limits after the critical outages — a
security-constrained OPF. Each post-outage state is the same
`optimization_model_base` model built on the network without that branch, one
Pyomo block per state under a parent model with the base case:
- *preventive*: every unit's active power is linked to the base case; a unit that
  holds a voltage keeps its set-point, any other its reactive output;
- *corrective*: each unit may move its active power by at most `n1_reach_pct` of
  its capacity (default 20) and change its set-point; the moves are split into
  up/down variables and costed by absolute value (plus a small quadratic term), so
  a plan changes as few units as it can.
Post-outage limits are soft (`scopf.soften`): a slack per branch current
(`n1_emergency_loading_pct`, default the network's limit: 100 % of rating on
the bundled networks) and per bus voltage (the
band; set-point buses stay hard), so a solution always exists and says what no
dispatch can secure. Two stages (`secure_first`): least total violation, then —
keeping it — least disturbance and smallest corrective actions. Outages: the
operator's (`n1_outages`, studied alone) or the critical ones from the
least-disturbance option's N-1 screen (`_critical_outages`, at most
`_N1_MAX_OUTAGES` = 8, the worst first), then the new dispatch is screened and
outages it fails are added (`_N1_ROUNDS` = 2). Outages that island a bus are
skipped with the reason. The result (`set: "n1"`, `n1_study`) holds least
disturbance, cheapest and the secure options; each carries `n1.screen` (the
ordinary N-1 sweep, `_n1_sweep`, with loading up to `n1_emergency_loading_pct` —
by default the network's own limit, the one a plain N-1 screen uses, so the two
agree), and a secure one `studied`, `secured`,
`not_secured` (what remains, by branch and bus name) and, corrective,
`corrective_plan`: per outage the actions (MW, set-point) — or `no_action_needed`
when a power flow of the dispatch without the branch already holds — each checked
by `_power_flow_check` on that network. `n1` with `near_optimal` is refused.

**Names** (`naming.py`, `GET/POST /api/names`): the operator renames buses, lines,
transformers, loads and units; every result uses the new name. A layer over the
network as loaded like the generator model (applied after it; saved with the
assumptions). What must not follow a rename stays on the row: `loaded_name` (a
bus's measurements are matched by it — `element_names.measurement_name` — and the
network fingerprint reads it, so saved proposals and assumptions stay this
network's) and `loaded_unit` (a unit's model, costs and nominal values are keyed by
it — `generators.unit_key`; the generator and cost endpoints translate names both
ways). Rebuilding the base refreshes the capacities (`PG_MAX_DATA`). Names are
unique per kind; `|`, `[`, `]` are reserved (they structure branch labels). Units of
a measured-substation network (rebuilt every tick) cannot be renamed.
`/api/grid_constants` gives the agent `network_id` (the network as loaded), so a
rename does not reset the conversation, and `names_key` (also in
`/api/assumptions`). Results echo the generator model both ways
(`changed_units` under the names now, `changed_units_as_loaded` as the settings
are kept). `/api/data/series` adds `renamed` ({data row name: bus name now}); the
measurement rows themselves keep the names they were filed under. A load's
label is its own name, else its bus as named now (its `substation_name` is the
measurement row it reads, not a name).

## Endpoints

| Group | Endpoints |
|---|---|
| **Scenario** | `GET /api/scenario`, `POST /api/scenario` (`resume\|ieee30\|smallgrid\|cigre_mv`) |
| **State / clock** | `GET /api/grid_constants`, `GET /api/time/current`, `GET /api/time/timeline`, `POST /api/time/advance` |
| **Upload** | `POST /api/network/upload`, `POST /api/data/upload` (`kind=measurements\|forecasts`), `GET /api/data/template` (a CSV for the loaded network: substation names, the first hour as example values, the optional reactive columns), `GET /api/data/quality`, `POST /api/network/snapshot` |
| **Security** | `POST /api/grid/rsa`, `POST /api/rsa/worst_case`, `POST /api/rsa/scan_scenarios`, `POST /api/rsa/probabilistic`, `POST /api/rsa/historical_risk`, `POST /api/grid/element_timeseries` |
| **Contingency (N-1)** | `POST /api/contingency/simulate`, `POST /api/contingency/simulate_all`, `POST /api/contingency/optimize` |
| **Flexibility / OPF** | `POST /api/flexibility/optimize`, `POST /api/flexibility/robust`, `POST /api/flexibility/envelope`, `POST /api/flexibility/hosting_capacity` |
| **KPIs** | `POST /api/kpi/evaluate` (one moment), `POST /api/kpi/over_time` (a window, in parallel) |
| **Network proposals** | `GET /api/proposals`, `POST /api/proposals/edit`, `DELETE /api/proposals/{id}`, `DELETE /api/proposals/{id}/edits/{n}`, `POST /api/proposals/compare` (`study=rsa\|n1\|opf\|scan` — `opf`: corrective dispatch on both; `scan`: both networks at every tick of a window; `against`: another proposal as the reference; `proposals`: up to 6 against one reference at one tick, with a ranking `table`) |
| **External data** *(optional)* | `POST /api/eddk/fetch`, `POST /api/eddk/push` |

Full request/response schemas are browsable at `/docs` while the server runs.

## Notes

- **Single process.** `app_data` is process-global; run with **one** worker
  (running multiple would duplicate the startup cost and the state).
- **Per-request isolation** comes from deep-copying the network on each call.
- Optimizer-backed endpoints (OPF / N-1 / KPIs) return **503** until the Ybus
  databases finish building at startup.
- The simulation clock only advances over measurements; forecasts are queried by
  timestamp, never stepped into.

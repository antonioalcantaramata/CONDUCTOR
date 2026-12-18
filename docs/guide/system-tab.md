# The System tab

The System tab shows the loaded network and everything CONDUCTOR assumes about
it. At the top: a single header line with the network's name, size, and voltage
level on the left, and an **Assumptions** popover on the right (highlighted with
the count of active changes whenever anything differs from the defaults). Open
**Assumptions** to inspect load power factor, generator models, costs, CIM layer
status, and nominal point — clicking any row jumps directly to its tab or
toggles the nominal point.

Four views: **Network map**, **CIM layer**, **Model assumptions** and
**Names**.

## Network map

A schematic of the network (connectivity, not geography), coloured by the
operating point in the sidebar: bus voltages, line and transformer loading,
generation and demand, the external grid. The subtitle names the moment and any
assumption that is not the default.

**Colour by** switches what the colours show: the **operating point** (above),
or what the [CIM layer](what-the-network-is.md) says each bus has — its units'
**energy source**, its **feeder**, or **what is known** (everything stated, something
read only from a name, something the network does not say). Hover over a bus for
each unit and load there, with its basis.

With proposals, choose which network to draw: the base or a proposal, and for a
proposal its own map or the **difference from the base**.

## CIM layer

The network's **CIM layer**: what each element is (a unit's energy source, a
load's category, a switch's normal state and role, each feeder) and how
CONDUCTOR knows it: **stated** by the network, read from a **name**,
**inferred** from the topology, or **unknown**. The agent answers from these
facts, the studies use them, and every answer is checked against them.

- **Tabs** below the headline KPI cards: **Overview** (sunburst + legend and
  external grid), **Look around** (where an element sits, how it is supplied,
  and what would lose supply without it), and one tab per element table
  (**Units**, **Loads**, **Lines**, **Buses**, …).
- **Edit** (pencil icon on hover) on a unit or a load sets what the network
  does not say (*Set what it is* → **Apply**); **Forget** goes back to what the
  network says.
- **Export** popover (top right): **Prepare CIM export…** writes the whole
  layer as CIM RDF/XML, JSON-LD, and a CGMES package; **As CGMES** checks
  round-trip power-flow equivalence; and **A proposal as a CIM difference**
  shows what a proposal adds, removes or changes in the layer as an IEC
  61970-552 difference model.
- **Possible data issues**: what in the network's own data looks inconsistent —
  a unit named "Solar Farm North" that the network types a CHP unit, a line
  joining two voltage levels, a transformer rated for another voltage, a load
  drawing negative power, loads cut off, a switch away from its normal state.
  Shown open when something is to check; the agent sees the same.

See [What the network is](what-the-network-is.md) for what each part shows.

## Model assumptions

What every study assumes beyond the data, organised into three tabs:
**Generators**, **Costs**, and **Load power factor** (click **Column guide**
inside *Generators* for a compact field reference). Changes apply from the next
study on; nothing has to be regenerated. CONDUCTOR can read and change all of
these when you ask. Earlier answers are not recomputed; they are marked when
computed under other settings (see
[Reading an answer](reading-an-answer.md#answers-computed-under-other-settings)).

### Generators

Each unit, grouped by how it is modelled, with an **Edit** button:

| Setting | Meaning |
| --- | --- |
| **Control** | *Voltage control*: holds its bus voltage; its reactive power is whatever that takes. *Fixed power factor*: reactive power in a fixed ratio to active power. *Fixed Q*: a set reactive output. Large synchronous machines usually control voltage; inverter-based units usually run at a fixed power factor |
| **V set-point** | The voltage a voltage-controlled unit (or condenser) holds |
| **Power factor** | For fixed-power-factor units, injecting or absorbing |
| **Reactive output** | For fixed-Q units: positive injects, negative absorbs |
| **Reactive range** | The unit's reactive limits. The optimisations respect them; power flows report each unit's reactive power against them |
| **Dispatchable** | Whether the optimisations may change the unit's active power |

Synchronous condensers have no active power: they always control voltage and
are never dispatched. **Reset all to as loaded** undoes every change.

When your data carry measured reactive generation, voltage-controlled units at
those buses can be switched to follow it with one click.

### Costs

Each unit's costs, in two tables with an **Edit** button per row, and — folded
under **Demand response and load relief** — what reducing each load costs.

| Figure | Meaning |
| --- | --- |
| **€/MWh, €/MW²h, €/h** | Production cost: €/h + €/MWh × P + €/MW²h × P² |
| **Up €/MWh** | What each MWh of upward redispatch costs |
| **Down €/MWh** | What each MWh of downward redispatch costs (for renewables, curtailment) |
| **Q €/Mvarh** | What each Mvarh of reactive power the unit is asked to inject or absorb costs |
| **External grid** | Its import price (production €/MWh); reactive exchange is free within a band (\|Q\| ≤ tan φ · \|P\|) and charged per Mvarh beyond it |
| **DR share %, DR €/MWh** | Per load: the share that can be reduced on request (demand response) and its price |
| **Relief €/MWh** | Per load: involuntary load relief beyond its demand response — the last resort (the value of lost load) |

The external grid has no up or down price, and refuses one: its exchange
follows from the units' redispatch and is priced at its import price. A
synchronous condenser (a voltage-controlled unit with under 1 MW of capacity)
has none until you give one.

**Source** says where each figure comes from: *case* (the network file's own
generation costs), *synthetic* (a fixed rule, shown under the tables) or
*changed* (by you or CONDUCTOR). In the Edit form, an emptied field goes back
to its default; **Back to defaults** resets one unit, **Reset all to defaults**
every unit.

The costs price the [corrective options](asking-questions.md#corrective-options)
and decide which one is cheapest. The default corrective dispatch minimises the
change in dispatch, so a cost does not change it. CONDUCTOR says so if asked.

No network file has demand-response figures, so every load starts with the same
synthetic ones — 10 % reducible at 150 €/MWh, relief at 3,000 €/MWh — until you
change them, for one load or many (*no demand response at Bus_4*). Loads are
reduced only when you ask for options (the **With demand response** option) or
when [redispatching the units is not enough](asking-questions.md#when-redispatching-the-units-is-not-enough).

### Load power factor

The power factor that gives each measured load its reactive power when the data
carry active power only (0.95 lagging by default). With measured reactive power,
it only fills gaps. One study can use another value without changing this
setting: *"rerun at power factor 0.90"*.

## Names

Give buses, lines, transformers, loads and units the names your team uses. One
tab per kind of element; **Edit** on a row opens the rename form, and
**Restore** gives back the name it was loaded with.

- Every chart, table and answer uses the new name from the next study on, and a
  bus's lines and transformers are relabelled with it.
- Your data stay matched to the names the network was loaded with: a renamed
  bus keeps its measurements. The Data tab shows it as "North (data: Bus_3)".
- Names must be unique within a kind; `|`, `[` and `]` are not allowed.
- Earlier answers keep the names they ran with and say so.
- CONDUCTOR can rename too: *"Rename Bus 3 to North."*

Renames, declarations, costs, generator models and the power factor are kept for the network
across restarts; see [Sessions and scenarios](sessions-and-scenarios.md). When
CONDUCTOR changes any of them in an answer, the answer says so and offers
**Undo** (see [Reading an answer](reading-an-answer.md#answers-that-changed-a-setting)).

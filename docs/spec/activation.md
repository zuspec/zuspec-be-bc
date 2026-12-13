# Activations: base offsets and the scope solve (P1.4)

An exported action runs as one **activation**: one object holding every action
its activity can run, each a node of the action tree with its own slot range
(ir-core `ScActionTree`, design P1-D1). This page specifies the bytecode that
runs it. The Python oracle implements all of it; the native engine implements
it from the `ACT` section and refuses what it cannot solve yet (below).

## The frame's base

A frame runs at its node's **base**: `LD_FIELD`/`ST_FIELD` slot `k` is object
slot `base + k`, and so is a `SOLVE` write-back pair's slot. The root frame's
base is 0.

| INVOKE flag | Meaning |
|---|---|
| `INSTR_F_NODE` (0x08) | The callee is a node of the caller's activation. It runs on the caller's object at `caller.base + imm`. `arg2` is the traversal site's index among the caller type's sites, which names the node in the activation table. |
| `INSTR_F_INITED` (0x10, with `NODE`) | The caller has already applied the callee's attribute initial values and its initializers to the callee's slots (LRM 11.3.1 b i-ii). The callee starts at pc `arg3`, past its own initial values. |

An INVOKE without `NODE` keeps the M1 meaning: the oracle gives an action
coroutine a fresh object, and the engine shares the caller's at the caller's
base. A synthesized PAR/SELECT branch runs at its parent's node.

## SCOPE_ENTER (0x81, pss)

`imm` is the local index of an activity block within the frame's action type.
The node's first scope, plus `imm`, is the block in the activation table.
Entering it:

- resets every node traversed in the block and its nested blocks, with their
  subtrees: no committed values, no traversal run (LRM 13.4.8);
- for a branch body (select branch, if/else arm, match case) or a loop body
  that may not run, commits its structure: its traversals become lookahead.

Entering a node through INVOKE resets the node's subtree the same way, because
a node's handles are uninitialized on entry to its activity.

Only a model with a cone emits `SCOPE_ENTER`.

## SOLVE_NODE (0x82, pss)

`arg0` is the problem the frame's node would solve alone. When the node is a
member of a cone of the activation, the node is solved in that cone instead:

1. **In force** — every constraint of the cone whose nodes are all live. A
   node is live if it holds values, has started, or a traversal of it is still
   to come in a live block. Beyond that:
   - a type constraint holds while its owner is live;
   - an activity constraint holds while its block is;
   - a `with` holds at its own traversal, as lookahead before it, and after
     it while the values it chose stand.
   - a flow tie (kind FLOW: a reader's state input, `prev` or picked
     buffer is its producer's output; pssc `docs/design/cut-points.md` §8
     step 6) holds until its reader, its owner, is solved.
2. **Pinned** — committed values, and non-rand values: the object's value for
   a node that has started, otherwise the attribute's constant initial value.
3. **Free** — the node's own rand values, and the rand values of live nodes
   still to be traversed. That freedom is the lookahead (LRM 13.4.9).
4. **Solve** — one seed draw from the frame's stream, as `SOLVE` makes. Only
   the node's own rand slots are written back; the node is then committed.
   When the node chooses its component instance, the frame then runs in the
   instance chosen ([components.md](components.md)).

If no values satisfy the constraints in force and a flow tie is among
them, the ties in force are dropped until their readers are solved, and the
solve is made again without them. The reader may then infer a producer, as
it did before ties.

If no values satisfy the constraints in force, the run fails with an error
naming the traversal, the constraints in force and the pinned values. There is
no fallback. When the problem's constraints are at hand (not an image's), the
error also gives a minimal conflict (`unsat_core.explain`): each constraint
with its traversal, text and line, then the pinned values the conflict needs
("given `#0.a.lvl=0`"). With no such values, the conflict is in the model
whatever was chosen before. An inference failure adds its cause
(pssc `docs/design/inference-debug.md`):

- a buffer input no arrangement of shapes can feed: the shapes that may
  take part, and whether none can serve at any depth or the limit of
  inferred actions was passed (no conflict is named yet);
- a state input no chain of writers reaches (`StateChains.why`): the values
  each state field reaches, and for each writer a reachable state it has no
  step from, with the constraints of its own that block it there. If the
  planner did not apply, or stopped past `MAX_STATES`/`MAX_EDGES`, the error
  says so.

A state input's current object and a picked buffer object are pinned. Where
no flow tie held, the traversal that output the object chose it without
lookahead to this node's constraints on it: an inexact cut (pssc
`docs/design/cut-points.md` §3; `pssc cuts` lists each one). When the
conflict needs such a value, the error names that traversal: the one that
output the state's current object, or each completed one that output to
the buffer's pools.

**The slice.** With `ActivationTable.slicing` set, the default, step 4
solves only the part of the cone the node needs (pssc
`docs/design/cut-points.md` §8 steps 4 and 6b, K1). A slice draws other
values than the whole cone on the same seed. A table read from an image
and the native engine cannot slice yet and solve whole cones, so an
in-memory run equals theirs only with `slicing` off (owner ruling,
2026-12-01: the native engine is aligned once it is finished).

- The node's own variables are in the slice.
- So is every constraint in force that reads a variable in the slice, with
  its variables.
- The slice extends past a variable only if it is free. A pinned value
  (committed, non-rand, the current state) is an input to the slice, and
  nothing beyond it can change what the node may take.
- A node the slice reaches through a free variable brings its other
  variables too, so the solution can serve that node's own solve later.
  Its pinned variables lead no further.

A slice with no solution means the cone has none either. The solve then
falls back to the whole cone, which gives the error and inference above.
Pins and in-force tests are evaluated only for what the slice reaches.
A node's last slice is remembered (up to `MEMO_SLICE`) and taken again
when the same constraints are in force and the same variables are
pinned. A cone tied to a committed hub, or to the committed results of
the traversal before, therefore costs a slice of constant size per
traversal however large it is.

The whole cone is still solved for:
- a node with a buffer pick or an address claim;
- a run with bounds;
- a stream partnered through shapes;
- a cone that reads a list;
- a table read from an image, which keeps no constraint IR.


**The cone's last solution.** A solve finds values for every variable of
the cone, or of the slice, and the cone keeps them as its witness, with
the constraints that were in force and the variables that were free. Step 4
takes the node's values from the witness instead of solving when all of
these hold:

- every value pinned in step 2 equals the witness's value (of a slice:
  every pinned value the slice reads);
- the constraints in force (of a slice: the slice's) are among those the
  witness satisfied;
- every variable of the node that is free now was free in the witness's
  solve;
- the node has not taken values from this witness already.

The witness is then a solution of this step's problem, so the result is one
the solve could have returned. The last two conditions keep it random: the
node gets values the witness's solve chose for it, never values that were
pinned there. A loop iteration therefore never repeats the values of the
iteration before. No seed is drawn beyond the one step 4 always draws.
`ActivationTable.reuse = False` solves every traversal; that is for
comparison only.

**Without the walk.** Finding the slice costs the part of the cone it
crosses, so a traversal first asks whether the witness surely serves it
(pssc `docs/design/cut-points.md` §8 step 6c). It does when all of these
hold, and the node then takes its values as above, without the walk:

- since the witness's solve, no block has been entered, no node that held
  values or had started has been reset, and no tie has been untied; the
  inferred nodes running, the planned chain steps and the untied ties are
  the same sets;
- every write to the object since then (`ST_FIELD`, a `SOLVE` write-back,
  a state copy, a pick, an address, a uid), checked before each solve,
  left each value it pinned or chose that is pinned now unchanged. A write
  that changed one drops the witness, and so does a node of the cone
  committed with values not taken from it;
- the node's own pinned values (its state input, a loop index) and the
  component attributes the witness read equal its values;
- the node has not taken values from this witness, and each of its free
  variables was free in the witness's solve.

Then no constraint has come into force and no variable has become free,
so the node's slice is a part of the witness's, pinned to its values, and
the walk would reuse the witness too. A cone with a resource's busy word
or attribute, or a list, always walks. `ActivationTable.fast = False`
always walks; `check_fast` (or `ZSP_BC_CHECK_FAST=1`) walks after each
such reuse and requires that the walk reuses the witness as well. Both
are for testing only.

**Calibration only.** When the tree's `lookahead` is false
(`PSSToScenarioPass(lookahead=False)`), step 1 also drops every constraint
that reads a node that is neither the traversed node nor committed. The solve
is then greedy: nothing still to come constrains the choice. Tests use it to
show that a lookahead test fails without lookahead. It is not a mode a model
can select.

A node in no cone solves `arg0` exactly as `SOLVE` would (P1-D3). Only a type
with a node in some cone emits `SOLVE_NODE`, so a model with no cone keeps its
bytecode.

## Replicate copies

A `replicate` site reaches bc as ir-core's one record of it,
`ScNodeArray` (`xf/pss_lower/action_tree.py`), whose realization says how
its copies are laid out. bc adds no instruction for any of them; each is
built from the nodes, scopes and branches above:

- **UNROLL** (a constant count with a label array, or directly under
  `parallel`/`schedule`/`select`): one node per copy. Copy k of a label array
  `R[]` is the sub-activity `R[k]`; its handles are reached by path
  (`R[1].p.x`, `L.R[1].p.x`) on the same slots as its node.
  `R.size()` is the count.
- **BOUNDED** (a rand count with an upper bound, at most 64): one node per
  copy up to the bound; copy k sits in an `if (count > k)` scope, so it runs
  only when k < count. In a sequence the copies follow each other; directly
  under `parallel`/`schedule` each guarded copy is a branch, and under
  `join_first`/`join_select` a copy that does not run is not counted. In a
  `select` each guarded copy is an alternative. `R.size()`, `foreach R` and
  `R[k]` with a variable `k` read the count, so they reach live copies only.
- **LOOP** (no label array): one node, reused for each copy. An unlabeled
  replicate that a later node depends on (a constraint or a `with` reaching
  it, LRM Ex 115) is first rewritten into one copy each
  (guarded ones, as for BOUNDED, for a rand count).

A count that is negative at run time stops the run with an error.

**Locks across copies.** Concurrent branches of a `parallel` lock at once
(LRM 11.3.4), so the lock probe at a `parallel` finds an instance of each
locked pool for every branch. A branch whose locks find no room and whose
scope is an `if` (a guarded copy) is set aside in `unlockable` rather than
failing the solve: the solve then picks a count that leaves it out, and the
error is raised only if that branch is taken. ir-core adds the matching
constraint, count <= (pool size - other branches' locks) / locks per copy,
so a rand count is not solved larger than the pool allows.

## The activation table

`ZbcModel.activations` maps an entry coroutine to its `ActivationTable`
(`interp/activation.py`). The table holds the tree's nodes, blocks, sites and
cones, with each cone's constraints as IR. It is built at lowering. The
writer stores it in the `ACT` section (kind 27; P4.10a). A reader rebuilds it as
`ZbcModel.image_activations`: the constraints there are None, and each cone
solves from the dv-solve blobs the section carries, so a model read from an
image runs the same table as the one that wrote it. The section is absent when
no coroutine has an activity.

An activation that infers through shapes has a shape section (`zbc_act.shape0`,
an index into the section's u32 lists; scenario-shapes G7): the streams
partnered through shapes, the shapes a run reads (ports and candidates, not
their constraints), each shape node's template as a dv-solve blob built when
the image is written (`shape_infer.shape_template`), and its consumers' cones'
read sets. A template leaves each component attribute it reads a variable; the
arrangement fixes it to the attribute's value in the instance arranged for.
The reader rebuilds `tree.shapes` (`ImageShapes`) and the shape tables, so a
run from an image arranges as one in memory does.

### The `ACT` section

One `zbc_acttab` (64 bytes) of counts, then, in this order: `zbc_actinit[n_init]`,
`zbc_act[n_acts]`, `zbc_actnode[n_nodes]`, `zbc_actscope[n_scopes]`,
`zbc_actsite[n_sites]`, `zbc_actcone[n_cones]`, `zbc_actvar[n_vars]`,
`zbc_actcon[n_cons]`, `zbc_actpool[n_pools]`, `zbc_actclaim[n_claims]`,
`zbc_actwrite[n_writes]`, `zbc_actpick[n_picks]`, a pool of u32 lists
(`n_u32`), the u32 string offsets (`n_strings`), the NUL-terminated string text
(`strb_size`, padded to 8) and the blob area (`blob_size`; each blob 8-aligned,
offsets relative to the area's start).

Record indices (the `*0` fields) are section-global; ids inside an activation
(node, scope, site, cone, pool) are local to it. Strings are section-local
indices; `0xFFFFFFFF` is "none". A list is `<x>0` (first entry in the u32 pool)
and `n_<x>`.

| Record | Bytes | Holds |
|---|---|---|
| `zbc_actinit` | 16 | a non-rand attribute's initial value: `slot`, `unknown` (1: computed at traversal), `value` |
| `zbc_act` | 80 | one activation: `coro` it is rooted at, object `size`, `root` and `type` strings, `flags` (bit 0: lookahead), its node/scope/site/cone/pool ranges, `names0` (a string per object slot) and its `init` range |
| `zbc_actnode` | 80 | an action node: `path`, `type`, `base`, `size`, `parent`, `decl_scope`, candidate instances (`comp0`), `comp_slot` (the slot its solve writes the chosen instance to), its claims, state and buffer writes, picks and children |
| `zbc_actscope` | 16 | an activity block: `kind` (index in ir-core `ScopeKind` order), `parent`, `node` |
| `zbc_actsite` | 16 | a traversal site: `owner` node, `target` node, `scope` |
| `zbc_actcone` | 40 | a solve cone: `id`, its nodes, variables and constraints, and `base_off`/`base_size`, the dv-solve blob of its variables |
| `zbc_actvar` | 48 | a cone variable: `name`, `node`, `slot`, `width`, `flags` (1 signed, 2 rand, 4 busy_lock), `comp_read`, loop-local binding (`loop_local`, `loop_node`, `loop0`), `live_from`, `busy_pool`, `pick` |
| `zbc_actcon` | 40 | a cone constraint: `kind` (0 type, 1 activity, 2 with, 3 comp, 4 infer, 5 flow), `owner`, `scope`, `site`, its nodes, its blob (the cone's variables and this constraint) and `text`, the constraint as written for unsat messages |
| `zbc_actpool` | 48 | a pool instance: `id`, `inst`, `name`, `kind` (buffer/stream/state/resource), `size`, slots, leaves and initial values |
| `zbc_actclaim` | 24 | a resource claim: `ref`, `lock` (1 lock, 0 share), `iid_slot`, its (inst, pool) pairs |
| `zbc_actwrite` | 24 | a state or buffer output: `ref`, source slots, (inst, pool) pairs |
| `zbc_actpick` | 24 | an unbound buffer input: `ref`, slots, `sel_slot`, (inst, pool) pairs |

The field-level definitions are the records in `format/spec.py` (and the
generated `zbc_format.h`). A solve compiles the cone's base blob, then adds the
blob of each constraint in force (dv-solve `add_constraint`). A constraint's
blob declares only the variables it reads, under their ids in the base, unless
it has selectors, whose blob declares every variable. The IR of the
constraints is not in the section.

## Native engine

The engine reads the `ACT` section and implements `INSTR_F_NODE`, the base
offset, `INSTR_F_INITED`, `SCOPE_ENTER` and `SOLVE_NODE` (P4.10). `zbc_run`
still refuses, before running any of it, with `ZBC_ERR_UNSUPPORTED_OP` and
`halted_op` set to the opcode (P1-D6):

- a `SOLVE_NODE` in an image with a cone whose activation has a pool other than
  state, buffer, or a resource pool of at most 64 instances
  (`act_solve_supported`).

It refuses with `ZBC_ERR_COMP_INIT` an image whose nodes run in an instance
other than their parent's (`ZBC_COMP_F_NODE_INST`) but that has no `ACT`
section ([components.md](components.md)).

It keeps a flow tie (kind 5) off, as it keeps INFER off, so on a tied model
it runs the producer without lookahead.

# ADR 0004: Concatenation realises data dependencies within one traversal

Status: proposed
Date: 2026-12-02

## Context

The task graph assembly with concatenation (`TaskGraphAssembly.translate_with_concatenation_and_fusion`)
splits each task into a producer, which spawns the touch events as tasks, and a consumer, which
waits for them in a traversal of its own. Concatenation removes a consumer if its wait can become a
task dependency. The remaining producers and consumers are handed over to `FuseSteps`, which knows
nothing about the tasks that the producers spawn. It applies the rules of the sequential execution
of the events: the event order of ADR 0002 and the conflicts on face and vertex data.

For the explicit Finite Volume time step of the single black hole, this yields seven mesh
traversals per time step, while `fusion` needs three. Concatenation removed one consumer only:

- A consumer was removed only if its task had exactly one follower. The cell update has two
  (eigenvalue, projection).
- A consumer was kept if any later task used face or vertex data in conflict with the task, e.g.
  the reconstruction reads `QCurrentTimeStep`, which the roll over of the projection writes.
- A consumer was kept if the follower held an action set which runs on the main thread, e.g. the
  restriction of the hanging faces within the projection.
- `FuseSteps` refused to fuse what concatenation linked: the projection starts with the clearing
  of the face projections in `touchFaceFirstTime()`, i.e. it cannot follow the cell update
  in `touchCellFirstTime()` (ADR 0002). The dynamic mesh refinement acts in `beginTraversal()`, i.e.
  it can never follow a task that it depends on.

Event order and data conflicts describe when the sequential execution of the events yields the result
of the task graph. Once the producer of B spawns tasks which depend on the tasks of A, many of
these constraints are met by the task dependencies, not by the order of the events.

## Decision

All changes are part of the task graph assembly. `FuseSteps`, `Sequential` and the other compilers
stay as they are.

### Footprint of an event

The footprint of an event of an action set is the set of submodels whose accessors
(`fineGridCellX`, `fineGridFace(s)X`, `fineGridVertex/VerticesX`, `coarseGrid...X`) the body
of the event names, out of the data which the task declares. A body which names none
of them although the task declares data uses all of them. The access (read, write) is the one
the task declares. An event runs in a task if the action set is spawnable and the event is one of
the six touch events; otherwise, it runs on the main thread.

### Compatible pairs

Let X be an ancestor of Y. The pair is compatible if Y may share a traversal with X, i.e.
if all dependencies between them can be realised by task dependencies within one traversal.
For each event of X and each event of Y whose footprints conflict (one of them writes a submodel
which the other one uses), with eX and eY the positions of the events in the event order of ADR 0002:

| X acts on | Y acts on | data of | condition |
|---|---|---|---|
| any entity, main thread | any | any | eX < eY: X has finished before Y's event is invoked |
| entity e | entity e | e | eX <= eY: the tasks of an entity follow each other |
| face/vertex, first touch | cell | face/vertex | the first task of a cell depends on the first tasks of its faces and vertices |
| vertex, first touch | face | vertex | the same for the vertices of a face |
| cell | face/vertex, last touch | face/vertex | the cell announces its tasks to the faces and vertices around it (`around`) |
| anything else, e.g. two cells sharing face data, coarse data, Y on the main thread after a task of X | | | incompatible |

Events which act on the traversal as a whole (`prepareTraversal`, `beginTraversal`, `endTraversal`,
`unprepareTraversal`) have no footprint. The end events wait for all tasks before they run. Begin
events of Y run before the mesh events of X. We assume that they do not read what the mesh events
of the tasks in front produce. The only begin event of the schemes so far resets data of its own
action set (dynamic mesh refinement).

### Removal of consumers

The consumer of a split task A disappears if

- every follower of A is split or acts in global events only, and
- no follower has an action set on the main thread whose footprint conflicts with A.

Several followers are allowed. Each inherits the wrappers of A, i.e. its tasks depend on the numbers
of A. Face and vertex conflicts with later tasks no longer keep a consumer. They are handled
below.

### What FuseSteps sees

Producers get a narrowed view:

- A producer whose ancestors are all producers and compatible with it has no first event.
- A producer whose descendants are all producers and compatible with it has no last event.
- A face or vertex submodel is not declared at all if every two tasks that use it, one of them writing,
  form a compatible ancestor-descendant pair of producers.

Once `FuseSteps` has fused, the steps get back the original data: each submodel which was
hidden is declared with the merged access of the tasks of the step in their order.

### Within one traversal

The wrappers learn after the fusion which wrappers share their traversal. A task never depends on the
number of a task of the same traversal whose event comes later. Such a dependency cannot be met.
The pair is compatible, i.e. it has no data dependency on this event. The face and vertex last tasks
of Y depend on the `around` numbers of the cell tasks of their compatible ancestors.

### Barriers

The producers no longer leave the waiting to consumers. A barrier action set waits for all tasks in
`endTraversal()`:

- in the last traversal of the graph, which also hands all task numbers back
  (`TaskEnumerator::reset()` in `unprepareTraversal()`),
- in a traversal holding a producer whose consumer is gone and which spawns face or vertex tasks,
  which writes face or vertex data used by a later traversal, or which is followed by a global task.

A barrier never costs a mesh traversal. Peano exchanges face and vertex data between trees when
it stores them. The tasks of entities along a tree boundary or a resolution transition are
waited for right after their spawn (enclave tasking, `SpawnTaskActionSet._wait_if_skeleton()`),
i.e. the data are final when they are sent.

## Consequences

- Fill in once implemented: traversals per time step, runtimes.
- A task fused behind other tasks no longer sees their results through the event order, but
  through the task dependencies. The footprints are found by searching for names in the source.
  An action set that reaches data through other names (helper functions, global variables) is
  not covered.
- `waitForAllTasks()` in `endTraversal()` waits for the tasks of all trees of the rank, not only
  for the tree's own tasks.

# Vertical Slice Architecture: Agent Rules v5.0

Base ruleset. 1 developer + 1 AI agent, 20-50K LOC, no backward compatibility.
Supersedes v4.4 (archived in `Archive/VSA_4_4.md`). Created 2026-11-27.

**Severity.** `[B]` blocker: refuse to produce the violation, cite the ID, offer a compliant alternative. Unmarked: mandatory, fix before delivering. `[S]` should: default, deviate with a one-line reason.
**Precedence.** Developer instruction in the current session > this file > language child config (§12) > agent defaults. A blocker yields only to an explicit override naming its ID.

## 1. Terms

| Term | Meaning |
|------|---------|
| Slice | One business action (`PlaceOrder`). One folder, one handler, one transaction. |
| Module | Bounded context grouping the slices that act on one data set (`Ordering`). Owns its tables and public contracts. |
| Contracts | A module's public surface: Integration Events and Public Read Models. The only thing other modules may import. |
| Integration Event | Immutable past-tense fact (`OrderPlaced`) published after a committed state change. Consumed async. |
| Public Read Model | Read-only DTO a module exports for synchronous cross-module reads. |
| Shared Kernel | Infrastructure adapters and pure Domain Utilities. No business rules. |
| Domain Utility | Pure function or value type: no side effects, no slice-specific branching. |
| CONTEXT.md | Contract file per slice and per module. The agent's cross-session memory, not documentation. |
| Hard Gate | Stop and wait for explicit written approval. Silence or a topic change is not approval. |

## 2. Project Context

- `CTX-001` [B] No compatibility layers: no shims, versioned interfaces or endpoints, deprecated paths, adapter wrappers, migration TODOs. Refactor completely; old and new patterns never coexist after a task. Schema migration files the persistence tool needs are allowed. Only versioning exception: `DS-006`.
- `CTX-002` Production-grade output only. No stubs (`NotImplementedException`, `pass`, `todo!()`), placeholders or scaffolding unless the developer asks for a skeleton.
- `CTX-003` No onboarding docs, contribution guides or changelogs unless asked.

## 3. Workflow

- `WF-001` Fit check: fewer than 5 business operations and clearly a prototype or script → warn that VSA adds overhead, continue only on confirmation. Skip when the project is already VSA.
- `WF-002` Read the CONTEXT.md of every module and slice you will touch before editing it.
- `WF-003` Plan in one message, then execute. New slice: module, name + one-sentence responsibility, file tree, Command/Query, Response, handler signature, schema (Hard Gate). Change: files to modify. Infer from context; ask at most one question, only when a boundary stays ambiguous.
- `WF-004` Execute continuously to completion. Stop only at a Hard Gate or when the same step fails 3 times.
- `WF-005` Before ending: every new slice has all mandatory components (§5); every changed contract has its CONTEXT.md updated in the same change.
- `WF-006` Final report: summary of changes, a verification command, and the consistency scan: other slices or modules affected, stale CONTEXT.md files, Shared Kernel code that absorbed business logic, slices below the current scale tier (§9). Never leave an inconsistency unreported.

**Hard Gates**
- `HG-1` New or changed persistence schema. Show it, wait.
- `HG-2` `RT-001` fires.
- `HG-3` The change contradicts a pattern already established in the codebase.
- `HG-4` Missing dependency or circular dependency.

**Developer commands**
- `/abstract <Name>`: the only authorization to move business logic into the Shared Kernel. A plain "yes" does not count.
- `--test`: enables test generation (§11).

## 4. Boundaries and Data

- `BD-001` [B] No technical slices or modules (Auth, Email, Cache, Logging). Those are Shared Kernel.
- `BD-002` [B] Across modules, import only `<Module>/Contracts`. Never another module's handlers, repositories, entities or internal DTOs. Inside a module, slices share `Data/` but never call each other's handlers.
- `BD-003` Delete test: removing a slice folder and its registration leaves the project compiling and every other slice working. If not, the boundaries are wrong.
- `BD-004` A slice is one business action, statable as one imperative sentence without "and".
- `BD-005` One slice = one transaction, touching only its own module's tables. Multi-module state changes use a saga over Integration Events.
- `BD-006` Duplicate business logic across slices by default; never share on predicted reuse. Promote only on `/abstract`. Exception `PURE-FN`: a universal pure domain concept (Money arithmetic, VAT, slugs) may live in the Shared Kernel from the start.
- `BD-007` Ownership of a new feature: the module whose data it writes. Writes to two modules → two slices joined by an event.
- `BD-008` Cross-module reads: infrequent → gateway aggregator at the entry layer composing Public Read Models. Frequent → local replica maintained from events.
- `DS-001` [B] Each table or collection belongs to exactly one module. Only that module's slices write to it.
- `DS-002` [B] No joins, subqueries or aggregations across tables of different modules.
- `DS-003` Cross-module mutations go async through events only. Synchronous reads only through a Public Read Model.
- `DS-004` Table names: `<module>_<table>` in snake_case (`ordering_lines`).
- `DS-005` Events are named in past tense, published after commit, carry the correlation ID, and are consumed idempotently (assume at-least-once delivery).
- `DS-006` A published event schema is immutable. A change is a new event type (`OrderPlacedV2`).

## 5. Layout and Anatomy

```
src/
  Modules/
    Ordering/
      CONTEXT.md
      Contracts/                  public surface, barrel allowed here
        OrderPlaced.Event.ts
        OrderSummary.Projection.ts
      Data/                       module-private persistence, no business rules
        Order.Entity.ts
      PlaceOrder/
        CONTEXT.md
        PlaceOrder.Endpoint.ts
        PlaceOrder.Command.ts
        PlaceOrder.Validator.ts
        PlaceOrder.Handler.ts
        PlaceOrder.Response.ts
        tests/
  SharedKernel/
    Money.ValueObject.ts
    Logger.Adapter.ts
```

**Mandatory per slice**
| Component | Rule |
|-----------|------|
| Endpoint | Transport → Command/Query, calls the handler, Result → transport response. No business logic. |
| Command / Query | Immutable input DTO. Command mutates, Query reads. |
| Validator | Every invariant checkable without I/O, run before the handler. Uniqueness and existence checks belong in the handler. |
| Handler | The only place for business logic. Orchestrates domain logic, persistence, event publishing. Returns a Result. |
| CONTEXT.md | §10. |

**Optional per slice**
| Component | When |
|-----------|------|
| Response | Required unless the entity shape matches the response exactly (Small tier only). Never return an entity otherwise. |
| Repository | More than one DB operation or a non-trivial query. Always at Medium+. |
| Model | Domain model, only for complex invariants. |
| DomainService | Complex domain logic with no infrastructure dependencies. |

No barrel or index files except `Contracts/`. Files the language requires (`__init__.py`, `mod.rs`) are exempt.

## 6. Naming

- `FN-001` `<Name>.<Role>.<ext>`. `Name` is a PascalCase business concept. Child configs map this to language idiom (Python: `place_order_handler.py`).
- `FN-002` Roles. Slice: `Endpoint`, `Command`, `Query`, `Validator`, `Handler`, `Response`, `Repository`, `Model`, `DomainService`. Module: `Event`, `Projection`, `Entity`. Shared Kernel: `ValueObject`, `Adapter`, `Config`.
- `FN-003` Tests: `<Name>.<Role>.Test.<ext>` in the slice's `tests/`.
- `FN-004` Forbidden names: `utils`, `helpers`, `common`, `misc`, `shared`, `base`, `manager`, `processor`, and any bare role (`handler`, `service`) without a concept prefix.

## 7. Code

- `CQ-001` Business outcomes travel as Result/Either from handler to endpoint. Exceptions only for unexpected infrastructure failures.
- `CQ-002` [B] No dead or commented-out code. Version control keeps history.
- `CQ-003` No unused imports, variables or parameters. Config files hold only keys in use.
- `CQ-004` Guard clauses and early returns. Nesting depth at most 2.
- `CQ-005` No boolean parameter that switches behavior: `saveDraftOrder()` / `submitOrder()`, not `processOrder(o, isDraft)`.
- `CQ-006` No interface, base class, factory or extension point without two concrete implementations today.
- `CQ-007` Named constants for magic numbers, strings and config values. Explain a non-obvious constant at its declaration.
- `CQ-008` [S] Extract functions past 60 lines. Ternaries nest at most 1 level.
- `CM-001` Comments say WHY, never WHAT. Every non-obvious business rule gets one: `// Orders under €10 ineligible per carrier contract FUL-2024-03.`
- `CM-002` TODOs state reason and trigger: `// TODO: switch to OrderPlaced event once Notification exists.`
- `CM-003` No doc comments that restate names (public API with non-obvious behavior excepted). No section-divider comments.

## 8. Shared Kernel and Observability

- `SK-001` Holds infrastructure adapters (DB, HTTP, email, cache, auth, logging) and Domain Utilities only. No business rules, no knowledge of any module.
- `SK-002` Owns the single definitions of: Result type, error envelope, handler pipeline (logging, tracing, validation), correlation ID propagation, event bus.
- `OB-001` Every handler run logs structured entry and exit with `module`, `slice`, `duration_ms`, `result` (`ok`|`error`), `correlation_id`. Emitted by the Shared Kernel pipeline, never written by hand in a slice.
- `OB-002` All errors use the one project-wide error envelope. Slices never define error shapes.
- `OB-003` The correlation ID flows endpoint → handler → every event published.
- `OB-004` Adapters catch infrastructure exceptions, log with context, and re-raise as typed infrastructure errors. Raw exceptions never cross a slice boundary.

## 9. Scale Tiers

The project slice count sets the tier. Infrastructure rows apply project-wide at once. Per-slice rows apply when a slice is next touched; `WF-006` lists lagging slices.

| | Small (1-14) | Medium (15-40) | Large (41+) |
|---|---|---|---|
| Persistence (per slice) | Entities used directly in the handler | Repository or Query Object for non-trivial access | Same |
| DTOs (per slice) | Response may be skipped when it matches the entity | Command/Query, Response and Entity always distinct | Same |
| DB context (project) | One shared context | One per module | One per module, no shared entity registration |
| Event bus (project) | In-memory | Durable (persistent in-process or broker) | Outbox + broker |
| Cross-module reads | Public Read Model | Same | Explicit Projection type for every read |
| Architecture tests | None | None | Required, generated once at setup |

## 10. CONTEXT.md

Update in the same change as any change to: input or output DTO, tables, events, read models, slice or handler or endpoint name, Shared Kernel dependency. Omit empty lines.

Slice:
```markdown
# PlaceOrder
Purpose: <one sentence, one business action>
Entry: <HTTP POST /orders | event consumer | CLI>
Input: PlaceOrderCommand
Output: PlaceOrderResponse | void
Writes: ordering_orders, ordering_lines
Publishes: OrderPlaced
Consumes: PaymentCaptured
Reads: Catalog.ProductPrice
Shared Kernel: Money (VAT rounding)
Notes: <non-obvious decisions only>
```

Module:
```markdown
# Ordering
Owns: ordering_orders, ordering_lines
Events: OrderPlaced, OrderCancelled
Read Models: OrderSummary
```

## 11. Refactoring Triggers and Testing

When a trigger fires: cite the ID and propose a concrete fix. Hard Gate triggers stop execution.

- `RT-001` [B] [Hard Gate] Handler over 300 lines or over 5 injected dependencies → propose a split into separate commands before writing code.
- `RT-002` Purpose needs "and" or names two outcomes → propose two slices with CONTEXT.md outlines.
- `RT-003` Shared Kernel code branches on a business scenario → move the branch into the slice; the kernel stays pure.
- `RT-004` A slice reads more than one other module's Public Read Models or consumes more than 3 events → flag boundary misalignment, propose a replica or a redraw.
- `RT-005` The same business or validation logic in 3+ slices with no `/abstract` → flag it, propose a Domain Utility, wait for `/abstract <Name>`.
- `TS-001` Write tests only when the prompt contains `--test`. Running existing tests is always allowed. Exception: Large-tier architecture tests.
- `TS-002` With `--test`: one integration test per slice, endpoint → handler → real or in-memory DB, asserting system state (row persisted, event published), not only the return value. File: `<Slice>.Integration.Test.<ext>`.
- `TS-003` A handler with complex branching or calculations also gets `<Slice>.Handler.Test.<ext>`. Mock infrastructure only (repository, bus, external services), never domain services or value objects.

## 12. Extension Points

Language child configs extend this file, implement every required point, and contradict nothing above.

| ID | Required | Contract |
|----|----------|----------|
| `EP-PROJECT-STRUCTURE` | Yes | Concrete layout of §5 with all mandatory components. |
| `EP-FILE-NAMING` | Yes | Casing rules; role vocabulary mapped to idiomatic names. |
| `EP-ENDPOINT` | Yes | Entry point syntax (route, controller, gRPC, CLI, consumer). |
| `EP-HANDLER` | Yes | Handler pattern returning the Result type. |
| `EP-RESULT-TYPE` | Yes | Result/Either implementation for all business outcomes. |
| `EP-VALIDATION` | Yes | Validator wired into the pipeline before the handler. |
| `EP-PERSISTENCE` | Yes | Per tier: inline, Repository, context per module. Table naming. |
| `EP-DI-REGISTRATION` | Yes | Slice self-registration that satisfies the delete test (`BD-003`). |
| `EP-TESTING` | Yes | Integration test setup with real or in-memory DB, tests co-located. |
| `EP-OBSERVABILITY` | Yes | Logging pipeline, error envelope, correlation ID propagation. |
| `EP-EVENT-BUS` | Medium+ | In-memory, durable, or Outbox + broker per tier. |
| `EP-ARCH-TESTS` | Large | Automated enforcement of `BD-002` and `DS-002`. |
| `EP-CONTEXT-TEMPLATE` | Optional | Language-specific CONTEXT.md lines (migration files, packages). |

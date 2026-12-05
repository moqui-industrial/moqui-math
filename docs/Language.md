# `.math` Language Specification

> Skeleton created in M0; full grammar, type rules, and lowering semantics will be populated in M2–M3.

## Structure

A `.math` file separates abstract definitions (`definition`, `graph`, `category`) from concrete model instances (`model ... where ...`):

- `definition <Name> ["<label>"] : <ModelType>, <UsageContext>`
- `model <Name> := <DefOrModel> [solved by <Method>] [starting from ...] [where ...]`
- `graph <Name> ["<label>"]`
- `category <Name> ["<label>"] : <CategoryType>`

## References

- Architecture & language decisions: [Decisions.md](Decisions.md)
- Providers & engine dispatch: [Providers.md](Providers.md)
- Worker protocol & isolation: [Worker.md](Worker.md)
- Porting & test oracles: [Porting.md](Porting.md)

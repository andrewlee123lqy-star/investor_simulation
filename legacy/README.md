# Legacy Stage-2 harness

`FormulaCheck_stage2_v1.cs` is the old C# formula-parity harness kept for
reference. It targets the pre-1.11.3 `StockDynamics.Step` model where the
synthetic producer/consumer fields (`production_factor`, `demand_factor`,
`sector_index`, ...) were computed inside `StockDynamics` itself.

VTETradingHub 1.11.3 moved daily revenue/cost, inventory, replenishment,
`SupplyCapacity`, inventory days and capacity utilization into
`WorldResourceLedger` / `IndustrialPlant`, so this harness no longer describes
the current model and is not run by `validate.py`.

The current cross-language check is the Stage-3 model forward parity project in
`../forward_parity/`, which verifies exported float32 model JSON against the
Python runtime (tolerance 1e-5).

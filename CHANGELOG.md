# Changelog

## 0.2.0

Knowledge is now matched to features by name, and empty knowledge no longer scores as an improvement.

- Every strategy copies weights by feature name, not position.
- The estimate no longer adds 0.2 x source performance regardless of the weights.
- `confidence` is the share of target features the source has.
- Non-finite input gives no improvement and no confidence.
- Progressive transfer stops after at most 10,000 steps.

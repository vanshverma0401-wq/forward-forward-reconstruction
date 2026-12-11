UV ?= uv

.PHONY: test prepare pilot-smoke pilot-full-size

test:
	$(UV) run --locked --no-editable pytest -q

prepare:
	$(UV) run --locked --no-editable ff-study prepare

pilot-smoke:
	$(UV) run --locked --no-editable ff-study pilot --config configs/pilot-smoke.json --output artifacts/pilot-smoke-2026-12-07

pilot-full-size:
	$(UV) run --locked --no-editable ff-study pilot --config configs/pilot-full-size.json --output artifacts/pilot-full-size-2026-12-07

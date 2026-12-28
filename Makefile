.PHONY: login sync test lint

login:            ## one-time Verys login (email + code) -> .auth/session.json, renewed unattended
	uv run chudp auth login

sync:
	uv sync --extra cuda

test:
	uv run pytest -q
	cd rust && cargo test --release

lint:
	uv run ruff check .
	cd rust && cargo clippy --all-targets --features python -- -D warnings

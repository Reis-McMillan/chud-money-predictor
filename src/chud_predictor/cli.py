"""`chudp` command line."""

from __future__ import annotations

import logging
import tomllib
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any

import typer

from .settings import Settings, load_settings

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Event-driven forecasts and replay of the Kalshi KXBTC15M order book.")
api_app = typer.Typer(help="chud-money API inspection.")
auth_app = typer.Typer(help="Verys login for the chud-money API.")
app.add_typer(api_app, name="api")
app.add_typer(auth_app, name="auth")

#: ms each way: for data to arrive, and again for an order to take effect
DELAYS = (10, 20, 30, 40, 50)

_state: dict[str, Any] = {"settings": None}
log = logging.getLogger("chudp")


def _settings() -> Settings:
    return _state["settings"]


def _utcnow() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


@app.callback()
def main(
    data_dir: Annotated[Path | None, typer.Option("--data-dir")] = None,
    env_file: Annotated[Path, typer.Option("--env-file")] = Path(".env"),
    verbose: Annotated[int, typer.Option("-v", count=True)] = 0,
) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose > 1 else logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    _state["settings"] = load_settings(env_file, data_dir)


# ---------------------------------------------------------------------------------------------
# auth

def _fail(msg: str, code: int = 2) -> None:
    typer.secho(msg, fg=typer.colors.RED, err=True)
    raise typer.Exit(code=code)


def _provider():
    from .auth import token_provider

    return token_provider(_settings())


def _report_session(session) -> None:  # noqa: ANN001
    typer.echo(f"saved {_settings().auth_file} (mode 600): {session.email}, roles {', '.join(session.roles) or 'none'}")


@auth_app.command("login")
def auth_login(
    email: Annotated[str | None, typer.Option(help="Verys account email")] = None,
    code: Annotated[str | None, typer.Option(help="the emailed 6-digit code (skips the prompt)")] = None,
    force: Annotated[bool, typer.Option("--force", help="ignore the saved session cookies and ask for a new code")] = False,
) -> None:
    """Sign in to Verys once (email + emailed code) and save a session that `chudp` renews unattended."""
    from .auth import AuthError, Session, VerysClient, mint_session

    s = _settings()
    kw = dict(audience=s.chud_money_client_id, redirect_uri=s.verys_redirect_uri, verys_url=s.verys_url, client_id=s.verys_client_id)
    try:
        if not force and s.auth_file.exists():
            # A saved 60-day cookie can mint a fresh refresh token with no email round trip.
            old = Session.load(s.auth_file)
            try:
                with VerysClient(s.verys_url, s.verys_client_id, cookies=old.cookies) as c:
                    session = mint_session(c, email=email or old.email, cookies=old.cookies, logged_in_at=old.logged_in_at, **kw)
                session.save(s.auth_file)
                typer.echo(f"reused the saved Verys session for {session.email}; no code needed")
                return _report_session(session)
            except AuthError as e:
                log.info("saved session unusable (%s); asking for a code", e)
                email = email or old.email
        email = email or typer.prompt("Verys email")
        with VerysClient(s.verys_url, s.verys_client_id) as c:
            c.send_code(email)
            typer.echo(f"a 6-digit code was emailed to {email} (valid 5 minutes)")
            code = code or typer.prompt("code")
            c.verify_code(email, code.strip())
            session = mint_session(c, email=email, cookies=c.cookies, logged_in_at=_utcnow(), **kw)
        session.save(s.auth_file)
        _report_session(session)
    except AuthError as e:
        _fail(str(e))


@auth_app.command("status")
def auth_status() -> None:
    """The saved session, and whether it still yields a token the API accepts."""
    from .auth import AuthError, Session, claims

    s = _settings()
    try:
        session = Session.load(s.auth_file)
    except AuthError as e:
        _fail(str(e))
    mode = oct(s.auth_file.stat().st_mode & 0o777)
    typer.echo(f"session   {s.auth_file} ({mode})")
    typer.echo(f"identity  {session.email}  sub {session.sub}")
    typer.echo(f"verys     {session.verys_url}  client {session.client_id}  audience {session.audience}")
    typer.echo(f"refresh   token age {session.refresh_age} (rotated {session.obtained_at}, login {session.logged_in_at})")
    try:
        tok = _provider().token()
    except AuthError as e:
        _fail(f"exchange  FAILED: {e}", code=1)
    c = claims(tok)
    exp = datetime.fromtimestamp(c["exp"], UTC).replace(tzinfo=None)
    typer.echo(f"exchange  ok: roles {c.get('roles')}, aud {c.get('aud')}, exp {exp} (in {exp - _utcnow()})")


@auth_app.command("token")
def auth_token(decode: Annotated[bool, typer.Option("--decode", help="print the (unverified) claims instead")] = False) -> None:
    """Print a valid chud-money access token on stdout (for `curl -H "Authorization: Bearer $(chudp auth token)"`)."""
    import json

    from .auth import AuthError, claims

    try:
        tok = _provider().token()
    except AuthError as e:
        _fail(str(e))
    typer.echo(json.dumps(claims(tok), indent=1) if decode else tok)


@auth_app.command("refresh")
def auth_refresh() -> None:
    """Force one renewal cycle: refresh the Verys token (or re-authorize from the saved cookie) and exchange."""
    from .auth import AuthError, Session

    s = _settings()
    try:
        before = Session.load(s.auth_file).refresh_token
        p = _provider()
        p.invalidate()
        p.token()
        after = Session.load(s.auth_file).refresh_token
    except AuthError as e:
        _fail(str(e))
    typer.echo("renewed: exchanged a new token; refresh token " + ("rotated" if before != after else "unchanged"))


@auth_app.command("logout")
def auth_logout() -> None:
    """Revoke our refresh token and delete the session file. The browser SPA's own session is untouched."""
    from .auth import AuthError, Session, VerysClient

    s = _settings()
    try:
        session = Session.load(s.auth_file)
    except AuthError as e:
        _fail(str(e))
    with VerysClient(session.verys_url, session.client_id) as c:
        c.revoke(session.refresh_token)
    s.auth_file.unlink(missing_ok=True)
    s.auth_file.with_suffix(".lock").unlink(missing_ok=True)
    typer.echo(f"revoked the refresh token and deleted {s.auth_file}")


# ---------------------------------------------------------------------------------------------
# data

def _api():
    from .api import ChudApi

    return ChudApi(_settings(), tokens=_provider())


def _specs(tables: str):
    from .api import DEFAULT_TABLES, TABLES

    names = DEFAULT_TABLES if tables == "default" else tuple(TABLES) if tables == "all" else tuple(tables.split(","))
    if any(n not in TABLES for n in names):
        raise typer.BadParameter(f"tables: default, all, or a comma list of {', '.join(TABLES)}")
    return [TABLES[n] for n in names]


def _day(s: str) -> date:
    try:
        return date.fromisoformat(s)
    except ValueError as e:
        raise typer.BadParameter(f"{s!r} is not a YYYY-MM-DD date") from e


TablesOpt = Annotated[str, typer.Option(help="default (brti, ticker, book), all, or a comma list")]
StartArg = Annotated[str, typer.Argument(help="first UTC day, YYYY-MM-DD")]
EndArg = Annotated[str, typer.Argument(help="last UTC day, inclusive")]


@api_app.command("info")
def api_info() -> None:
    """What the API still holds per table, and the hours on disk."""
    from .api import TABLES, ApiError

    api = _api()          # /{tag} and /healthz are public: no token is fetched here
    detail = api.market()
    m, qdb = detail["market"], detail.get("questdb") or {}
    typer.echo(f"{_settings().api_base} {api.health()}; market {m['tag']}; summary refreshed {qdb.get('refreshed_at')}" + (f" [error: {qdb['error']}]" if qdb.get("error") else ""))
    for spec in TABLES.values():
        try:
            b = api.bounds(spec)
        except ApiError:                                 # a backend older than the table
            typer.echo(f"{spec.name:16s} not served by this backend")
            continue
        local = sorted((_settings().raw_dir / spec.table).glob("date=*/*.parquet"))
        span = f"{local[0].parent.name[5:]} .. {local[-1].parent.name[5:]}" if local else "none"
        typer.echo(f"{spec.name:16s} API {b.rows:>13,} rows, {b.min_ts} .. {b.max_ts}; on disk {len(local)} hours, {span}")


@app.command()
def download(
    tables: TablesOpt = "default",
    start: Annotated[str | None, typer.Option(help="first UTC day to fetch from the API")] = None,
    end: Annotated[str | None, typer.Option(help="last UTC day to fetch from the API")] = None,
    jobs: Annotated[int, typer.Option(help="concurrent API exports; the API allows 10 per user")] = 4,
    archive: Annotated[bool, typer.Option(help="mirror the archive bucket")] = True,
    api: Annotated[bool, typer.Option(help="fetch the hours the archive lacks from the API")] = True,
) -> None:
    """Raw tables into data/raw/<table>/date=YYYY-MM-DD/HH.parquet. Files already there are kept."""
    from .download import fill_from_api, sync_archive

    s, specs, failed = _settings(), _specs(tables), 0
    if archive:
        sync_archive(s.raw_dir, specs, s.archive_bucket, s.archive_service_account)
    if api:
        client = _api()
        for spec in specs:
            got = fill_from_api(client, s.raw_dir, spec, _day(start) if start else None, _day(end) if end else None, jobs)
            typer.echo(f"[{spec.name}] {got}")
            failed += got["failed"]
    if failed:
        raise typer.Exit(code=1)


@app.command()
def kalshi(start: StartArg, end: EndArg, trades: Annotated[bool, typer.Option(help="also the trade tape, about half an hour per day")] = True) -> None:
    """Strikes, results and trades from Kalshi's public API, newest day first. Resumable."""
    from .kalshi import Kalshi, fetch_markets, fetch_trades

    k, raw = Kalshi(), _settings().raw_dir
    lo, day = _day(start), _day(end)
    typer.echo(f"{fetch_markets(k, lo, day, raw)} settled markets")
    while trades and day >= lo:
        fetch_trades(k, day, raw)
        day -= timedelta(days=1)


@app.command()
def build(start: StartArg, end: EndArg, jobs: int = 10) -> None:
    """Rebuild the books and cache every touch event for training."""
    from .dataset import build as _build

    infos = _build(_settings().raw_dir, _settings().events_dir, _day(start), _day(end), jobs)
    typer.echo(f"{sum(len(i['windows']) for i in infos):,} markets, {sum(i['events'] for i in infos):,} events")


@app.command()
def extras(start: StartArg, end: EndArg, jobs: int = 10) -> None:
    """Add trade flow, the index by arrival and Coinbase to days already built. Needs trades and the Coinbase tables."""
    from .coinbase import build as _quotes
    from .dataset import extras as _extras

    s = _settings()
    typer.echo(f"{_quotes(s.raw_dir, s.coinbase_dir, _day(start) - timedelta(days=1), _day(end), jobs):,} new Coinbase quotes")
    for i in _extras(s.raw_dir, s.coinbase_dir, s.events_dir, _day(start), _day(end), jobs):
        typer.echo(f"{i['day']} markets without trades {i['no_trades']}, spot {i['spot']:.1%}, futures {i['perp']:.1%}")


@app.command()
def train(
    name: Annotated[str, typer.Argument(help="run name, under data/runs")],
    config: Annotated[Path | None, typer.Option(help="TOML with TrainConfig fields")] = None,
) -> None:
    """Train the forecaster; the best checkpoint by validation pinball loss is kept."""
    from .train import TrainConfig
    from .train import train as _train

    _train(_settings().events_dir, _settings().runs_dir / name, TrainConfig(**(tomllib.loads(config.read_text()) if config else {})))


@app.command()
def forecast(name: Annotated[str, typer.Argument(help="run name")], start: StartArg, end: EndArg) -> None:
    """Write a run's forecasts for every market of some days, for `backtest`."""
    from .backtest import write_forecasts
    from .store import Store
    from .train import day_range, load

    run = _settings().runs_dir / name
    model = load(run / "best.pt")
    n = sum(write_forecasts(model, Store(_settings().events_dir, [d], extras=model.cfg.extras), run / "forecasts") for d in day_range(start, end))
    typer.echo(f"{n} markets written")


@app.command()
def label(start: StartArg, end: EndArg, jobs: int = 12) -> None:
    """Replay hypothetical orders to label whether they fill and what the fill is worth. Needs trades."""
    from .orders import build_day
    from .train import day_range

    s = _settings()
    for d in day_range(start, end):
        typer.echo(f"{d} {build_day(s.raw_dir, s.events_dir, s.orders_dir, d, jobs=jobs)} markets")


@app.command()
def train_fills(
    name: Annotated[str, typer.Argument(help="run name, under data/runs")],
    config: Annotated[Path | None, typer.Option(help="TOML with OrderConfig fields, e.g. `trunk`")] = None,
) -> None:
    """Train the fill-aware model on top of a trained forecaster."""
    from .orders import OrderConfig
    from .orders import train as _train

    _train(_settings().events_dir, _settings().orders_dir, _settings().runs_dir / name, OrderConfig(**(tomllib.loads(config.read_text()) if config else {})))


@app.command()
def values(
    name: Annotated[str, typer.Argument(help="fill-aware run name")],
    start: StartArg,
    end: EndArg,
    delay: Annotated[list[float] | None, typer.Option(help="ms, used for data and for orders (repeatable)")] = None,
) -> None:
    """Write a fill-aware run's values for every market of some days, for `backtest --values`. About 3.5 GB per day and delay."""
    from .orders import load_orders, write_values
    from .store import Store
    from .train import day_range

    run = _settings().runs_dir / name
    model, trips = load_orders(run / "best.pt"), tuple(2 * d for d in delay or DELAYS)
    n = sum(write_values(model, Store(_settings().events_dir, [d], extras=model.cfg.extras), run / "values", trips) for d in day_range(start, end))
    typer.echo(f"{n} markets written")


@app.command()
def backtest(
    start: StartArg,
    end: EndArg,
    run: Annotated[str | None, typer.Option(help="run whose forecasts drive the model policies")] = None,
    values: Annotated[str | None, typer.Option(help="fill-aware run whose values drive the value policies")] = None,
    exits: Annotated[list[str] | None, typer.Option("--exit", help="how value policies close: none, best or peak (repeatable)")] = None,
    threshold: Annotated[list[float] | None, typer.Option(help="edge thresholds in $0.001 (repeatable)")] = None,
    horizon: Annotated[int, typer.Option(help="index into the horizons: 16, 32, 64, 128 events for --run; 100, 300, 1000, 3000 ms for --values")] = 3,
    hysteresis: float = 0.0,
    delay: Annotated[list[float] | None, typer.Option(help="ms, used for data and for orders (repeatable)")] = None,
    size: Annotated[float, typer.Option(help="contracts per order")] = 10,
    max_pos: float = 100,
    out: Annotated[Path | None, typer.Option(help="write the per-market rows here")] = None,
) -> None:
    """Replay resting-order policies: always, the forecast's with --run, the fill-aware ones with --values."""
    import polars as pl

    from .backtest import Scenario, summarise
    from .backtest import run as _run
    from .strategy import Policy

    s = _settings()
    policies = [Policy("always")] + ([Policy("model", t, horizon, hysteresis) for t in threshold or [0.0]] if run else [])
    if values:
        if bad := set(exits or ()) - {"none", "best", "peak"}:
            raise typer.BadParameter(f"--exit: none, best or peak, not {', '.join(sorted(bad))}")
        policies += [Policy("value", t, horizon, hysteresis, "" if x == "none" else x) for t in threshold or [0.0] for x in exits or ["none", "best", "peak"]]
    scenarios = [Scenario(d, d, q, size, max_pos) for d in delay or DELAYS for q in ("pessimistic", "random", "optimistic")]
    df = _run(s.raw_dir, _day(start), _day(end), policies, scenarios, s.runs_dir / run / "forecasts" if run else None, values=s.runs_dir / values / "values" if values else None)
    if out:
        df.write_parquet(out)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=220, float_precision=3):
        typer.echo(summarise(df))


if __name__ == "__main__":
    app()

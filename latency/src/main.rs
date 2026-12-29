//! Latency probes from this box to Kalshi (and Coinbase). Every mode appends CSV rows under `--out`.
//!
//!   rtt       TCP connect time to every address of each host (one SYN round trip)
//!   http      timed requests on one warm connection, HTTP/1.1 or HTTP/2, signed if a key is given
//!   sign      cost of building the signature headers
//!   ws        engine timestamp -> receipt for orderbook_delta / ticker / trade, several connections per host
//!   orders    post-only 1-contract order far from the touch, then cancel; each create fires on a book event
//!   coinbase  trade time -> receipt on the Exchange and Advanced Trade feeds
//!
//! Clocks: `recv_ns` and `send_ns` are CLOCK_REALTIME on this box (chrony against the AWS time service).
//! Kalshi's `ts_ms` is the matching engine's clock and `sending_ts_ms` is when a gateway queued the message.

use std::fs::{create_dir_all, OpenOptions};
use std::io::{BufWriter, Write};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, bail, Context, Result};
use base64::Engine as _;
use clap::{Args, Parser, Subcommand};
use ed25519_dalek::pkcs8::DecodePrivateKey;
use ed25519_dalek::{Signer as _, SigningKey};
use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};
use tokio::sync::{mpsc, watch};
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::Message;

const READ: &str = "https://external-api-read.kalshi.com";
const TRADE: &str = "https://external-api.kalshi.com";
const API: &str = "/trade-api/v2";
const WS_PATH: &str = "/trade-api/ws/v2";

#[derive(Parser)]
struct Cli {
    /// Directory for the CSV files.
    #[arg(long, default_value = "../data/latency", global = true)]
    out: PathBuf,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Args, Clone)]
struct Key {
    /// Ed25519 private key, PKCS#8 PEM.
    #[arg(long)]
    key: Option<PathBuf>,
    #[arg(long)]
    key_id: Option<String>,
}

#[derive(Subcommand)]
enum Cmd {
    Rtt {
        /// host:port, repeated.
        #[arg(required = true)]
        hosts: Vec<String>,
        #[arg(long, default_value_t = 50)]
        n: usize,
    },
    Http {
        url: String,
        #[arg(long, default_value_t = 200)]
        n: usize,
        #[arg(long, default_value_t = 250)]
        interval_ms: u64,
        #[arg(long)]
        h1: bool,
        #[command(flatten)]
        key: Key,
    },
    Sign {
        #[command(flatten)]
        key: Key,
    },
    Ws {
        #[arg(long, default_values_t = ["external-api-ws.kalshi.com".to_string(), "api.elections.kalshi.com".to_string()])]
        host: Vec<String>,
        #[arg(long, default_value_t = 2)]
        conns: usize,
        #[arg(long, default_value = "KXBTC15M")]
        series: String,
        #[arg(long, default_value_t = 24.0)]
        hours: f64,
        #[command(flatten)]
        key: Key,
    },
    Orders {
        #[arg(long, default_value = "KXBTC15M")]
        series: String,
        #[arg(long, default_value_t = 200)]
        pairs: usize,
        /// Seconds between pairs.
        #[arg(long, default_value_t = 60.0)]
        gap_s: f64,
        /// Our bid, in dollars. Far below the touch.
        #[arg(long, default_value = "0.0100")]
        price: String,
        /// Skip a pair when the best yes bid is below this, so the order stays far from the touch.
        #[arg(long, default_value_t = 0.05)]
        min_bid: f64,
        /// Contracts per order; fractions are allowed down to 0.01.
        #[arg(long, default_value = "1.00")]
        count: String,
        /// How long the order rests before the cancel.
        #[arg(long, default_value_t = 500)]
        rest_ms: u64,
        #[arg(long)]
        h1: bool,
        #[command(flatten)]
        key: Key,
    },
    Coinbase {
        #[arg(long, default_value_t = 1.0)]
        hours: f64,
    },
}

fn now_ns() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos() as u64
}

/// Append-only CSV, one file per mode and start time.
#[derive(Clone)]
struct Csv(Arc<Mutex<BufWriter<std::fs::File>>>);

impl Csv {
    fn open(dir: &Path, name: &str, header: &str) -> Result<Csv> {
        create_dir_all(dir)?;
        let path = dir.join(format!("{name}-{}.csv", chrono::Utc::now().format("%Y%m%dT%H%M%S")));
        let mut w = BufWriter::new(OpenOptions::new().create_new(true).write(true).open(&path)?);
        writeln!(w, "{header}")?;
        eprintln!("writing {}", path.display());
        let csv = Csv(Arc::new(Mutex::new(w)));
        let c = csv.clone();
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(1)).await;
                c.flush();
            }
        });
        Ok(csv)
    }
    fn row(&self, line: std::fmt::Arguments) {
        let mut w = self.0.lock().unwrap();
        let _ = writeln!(w, "{line}");
    }
    fn flush(&self) {
        let _ = self.0.lock().unwrap().flush();
    }
}

struct Signer {
    id: String,
    key: SigningKey,
}

impl Signer {
    fn load(k: &Key) -> Result<Signer> {
        let (Some(path), Some(id)) = (&k.key, &k.key_id) else { bail!("--key and --key-id are required") };
        let pem = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let key = SigningKey::from_pkcs8_pem(pem.trim()).map_err(|e| anyhow!("{}: not an Ed25519 PKCS#8 key: {e}", path.display()))?;
        Ok(Signer { id: id.clone(), key })
    }
    /// (timestamp, signature) over `<ms><METHOD><path>`; the path has no query string.
    fn sign(&self, method: &str, path: &str) -> (String, String) {
        let ts = (now_ns() / 1_000_000).to_string();
        let sig = self.key.sign(format!("{ts}{method}{path}").as_bytes());
        (ts, base64::engine::general_purpose::STANDARD.encode(sig.to_bytes()))
    }
    fn apply(&self, req: reqwest::RequestBuilder, method: &str, path: &str) -> reqwest::RequestBuilder {
        let (ts, sig) = self.sign(method, path);
        req.header("KALSHI-ACCESS-KEY", &self.id).header("KALSHI-ACCESS-TIMESTAMP", ts).header("KALSHI-ACCESS-SIGNATURE", sig)
    }
}

fn client(h1: bool) -> Result<reqwest::Client> {
    let mut b = reqwest::Client::builder()
        .tcp_nodelay(true)
        .pool_max_idle_per_host(1)
        .pool_idle_timeout(None)
        .tcp_keepalive(Duration::from_secs(30))
        .timeout(Duration::from_secs(10));
    b = if h1 { b.http1_only() } else { b.http2_keep_alive_interval(Duration::from_secs(20)).http2_keep_alive_while_idle(true) };
    Ok(b.build()?)
}

fn summary(label: &str, ms: &mut [f64]) {
    if ms.is_empty() {
        println!("{label}: no samples");
        return;
    }
    ms.sort_by(|a, b| a.total_cmp(b));
    let q = |p: f64| ms[((ms.len() - 1) as f64 * p).round() as usize];
    println!("{label}: n={} min={:.2} p50={:.2} p90={:.2} p99={:.2} max={:.2} ms", ms.len(), ms[0], q(0.5), q(0.9), q(0.99), ms[ms.len() - 1]);
}

async fn rtt(out: &Path, hosts: Vec<String>, n: usize) -> Result<()> {
    let csv = Csv::open(out, "rtt", "t_ns,host,addr,connect_ms")?;
    for host in hosts {
        let addrs: Vec<SocketAddr> = tokio::net::lookup_host(&host).await?.filter(SocketAddr::is_ipv4).collect();
        for addr in addrs {
            let mut ms = Vec::new();
            for _ in 0..n {
                let t = Instant::now();
                match tokio::time::timeout(Duration::from_secs(3), tokio::net::TcpStream::connect(addr)).await {
                    Ok(Ok(_)) => {
                        let d = t.elapsed().as_secs_f64() * 1e3;
                        csv.row(format_args!("{},{host},{addr},{d:.4}", now_ns()));
                        ms.push(d);
                    }
                    other => eprintln!("{host} {addr}: {other:?}"),
                }
                tokio::time::sleep(Duration::from_millis(40)).await;
            }
            summary(&format!("{host} {addr}"), &mut ms);
        }
    }
    csv.flush();
    Ok(())
}

async fn http(out: &Path, url: String, n: usize, interval_ms: u64, h1: bool, key: Key) -> Result<()> {
    let signer = if key.key.is_some() { Some(Signer::load(&key)?) } else { None };
    let c = client(h1)?;
    let path = reqwest::Url::parse(&url)?.path().to_string();
    let csv = Csv::open(out, "http", "send_ns,url,version,signed,status,total_ms")?;
    let mut ms = Vec::new();
    let mut version = String::new();
    for i in 0..n + 1 {
        let mut req = c.get(&url);
        let send = now_ns();
        let t = Instant::now();
        if let Some(s) = &signer {
            req = s.apply(req, "GET", &path);
        }
        let resp = req.send().await?;
        let status = resp.status().as_u16();
        version = format!("{:?}", resp.version());
        let _ = resp.bytes().await?;
        let d = t.elapsed().as_secs_f64() * 1e3;
        // The first request pays for the TCP and TLS handshakes.
        if i == 0 {
            println!("{url}: first request {d:.2} ms, status {status}, {version}");
        } else {
            csv.row(format_args!("{send},{url},{version},{},{status},{d:.4}", signer.is_some()));
            ms.push(d);
        }
        tokio::time::sleep(Duration::from_millis(interval_ms)).await;
    }
    summary(&format!("{url} {version} warm"), &mut ms);
    csv.flush();
    Ok(())
}

fn sign_bench(key: Key) -> Result<()> {
    let s = match Signer::load(&key) {
        Ok(s) => s,
        Err(_) => {
            eprintln!("no key given: timing a throwaway Ed25519 key");
            Signer { id: "bench".into(), key: SigningKey::from_bytes(&[7u8; 32]) }
        }
    };
    let n = 20_000;
    let t = Instant::now();
    for _ in 0..n {
        std::hint::black_box(s.sign("POST", "/trade-api/v2/portfolio/events/orders"));
    }
    println!("sign: {:.2} us per request", t.elapsed().as_secs_f64() * 1e6 / n as f64);
    Ok(())
}

#[derive(Clone, Debug, Default, PartialEq)]
struct Market {
    ticker: String,
    exchange_index: i64,
    close_ns: u64,
    open_ns: u64,
    yes_bid: f64,
}

/// The market of the series that is open now and closes first.
async fn current_market(c: &reqwest::Client, series: &str) -> Result<Market> {
    let v: Value = c.get(format!("{READ}{API}/markets")).query(&[("series_ticker", series), ("status", "open"), ("limit", "20")]).send().await?.error_for_status()?.json().await?;
    let ns = |m: &Value, k: &str| m[k].as_str().and_then(|s| chrono::DateTime::parse_from_rfc3339(s).ok()).and_then(|t| t.timestamp_nanos_opt()).unwrap_or(0) as u64;
    let now = now_ns();
    v["markets"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|m| Market {
            ticker: m["ticker"].as_str().unwrap_or("").to_string(),
            exchange_index: m["exchange_index"].as_i64().unwrap_or(-1),
            close_ns: ns(m, "close_time"),
            open_ns: ns(m, "open_time"),
            yes_bid: m["yes_bid_dollars"].as_str().and_then(|s| s.parse().ok()).unwrap_or(0.0),
        })
        .filter(|m| m.close_ns > now && m.open_ns <= now)
        .min_by_key(|m| m.close_ns)
        .ok_or_else(|| anyhow!("no open {series} market"))
}

fn follow_market(series: String) -> watch::Receiver<Market> {
    let (tx, rx) = watch::channel(Market::default());
    tokio::spawn(async move {
        let c = client(false).unwrap();
        loop {
            match current_market(&c, &series).await {
                Ok(m) => {
                    tx.send_if_modified(|cur| if *cur != m { *cur = m; true } else { false });
                }
                Err(e) => eprintln!("market lookup: {e:#}"),
            }
            tokio::time::sleep(Duration::from_secs(6)).await;
        }
    });
    rx
}

/// One message as the order loop needs it.
#[derive(Debug)]
struct Event {
    recv_ns: u64,
    kind: String,
    ticker: String,
    ts_ms: u64,
    own: bool,
}

const WS_HEADER: &str = "recv_ns,host,conn,type,ticker,sid,seq,clock,ts_ms,sending_ts_ms,client_order_id,status";

/// One websocket connection, reconnecting forever. Subscribes `channels` to the current market
/// (private channels take no market) and logs one row per message.
async fn ws_conn(host: String, conn: usize, channels: Vec<&'static str>, signer: Arc<Signer>, mut market: watch::Receiver<Market>, csv: Csv, events: Option<mpsc::UnboundedSender<Event>>) {
    let private = channels.iter().all(|c| matches!(*c, "user_orders" | "fill"));
    loop {
        let run = async {
            let mut req = format!("wss://{host}{WS_PATH}").into_client_request()?;
            let (ts, sig) = signer.sign("GET", WS_PATH);
            for (k, v) in [("KALSHI-ACCESS-KEY", signer.id.clone()), ("KALSHI-ACCESS-TIMESTAMP", ts), ("KALSHI-ACCESS-SIGNATURE", sig)] {
                req.headers_mut().insert(k, v.parse()?);
            }
            let (mut ws, _) = tokio_tungstenite::connect_async(req).await?;
            eprintln!("{host}#{conn}: connected");
            let mut id = 0;
            let mut subscribed = String::new();
            if private {
                ws.send(Message::Text(json!({"id": 1, "cmd": "subscribe", "params": {"channels": channels}}).to_string().into())).await?;
            }
            loop {
                let ticker = market.borrow().ticker.clone();
                if !private && !ticker.is_empty() && ticker != subscribed {
                    for ch in &channels {
                        id += 1;
                        ws.send(Message::Text(json!({"id": id, "cmd": "subscribe", "params": {"channels": [ch], "market_tickers": [ticker]}}).to_string().into())).await?;
                    }
                    subscribed = ticker;
                }
                tokio::select! {
                    _ = market.changed() => {}
                    m = ws.next() => {
                        let recv_ns = now_ns();
                        let text = match m.ok_or_else(|| anyhow!("closed"))?? {
                            Message::Text(t) => t,
                            Message::Close(f) => bail!("closed: {f:?}"),
                            _ => continue,
                        };
                        let v: Value = serde_json::from_str(text.as_str())?;
                        let kind = v["type"].as_str().unwrap_or("");
                        let msg = &v["msg"];
                        if kind == "error" || kind == "subscribed" || kind == "ok" {
                            eprintln!("{host}#{conn}: {text}");
                        }
                        let u = |x: &Value| x.as_u64().map(|n| n.to_string()).unwrap_or_default();
                        let ts_ms = msg["ts_ms"].as_u64().or(msg["last_updated_ts_ms"].as_u64()).or(msg["created_ts_ms"].as_u64());
                        let ticker = msg["market_ticker"].as_str().or(msg["ticker"].as_str()).unwrap_or("");
                        let coid = msg["client_order_id"].as_str().unwrap_or("");
                        csv.row(format_args!(
                            "{recv_ns},{host},{conn},{kind},{ticker},{},{},{},{},{},{coid},{}",
                            u(&v["sid"]), u(&v["seq"]), u(&msg["clock"]), ts_ms.map(|n| n.to_string()).unwrap_or_default(), u(&v["sending_ts_ms"]), msg["status"].as_str().unwrap_or("")
                        ));
                        if let (Some(tx), Some(ts_ms)) = (&events, ts_ms) {
                            let _ = tx.send(Event { recv_ns, kind: kind.to_string(), ticker: ticker.to_string(), ts_ms, own: !coid.is_empty() });
                        }
                    }
                }
            }
            #[allow(unreachable_code)]
            Ok::<(), anyhow::Error>(())
        };
        if let Err(e) = run.await {
            eprintln!("{host}#{conn}: {e:#}; reconnecting");
        }
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
}

async fn ws(out: &Path, hosts: Vec<String>, conns: usize, series: String, hours: f64, key: Key) -> Result<()> {
    let signer = Arc::new(Signer::load(&key)?);
    let csv = Csv::open(out, "ws", WS_HEADER)?;
    let market = follow_market(series);
    for host in hosts {
        for conn in 0..conns {
            tokio::spawn(ws_conn(host.clone(), conn, vec!["orderbook_delta", "ticker", "trade"], signer.clone(), market.clone(), csv.clone(), None));
        }
    }
    tokio::select! {
        _ = tokio::time::sleep(Duration::from_secs_f64(hours * 3600.0)) => {}
        _ = tokio::signal::ctrl_c() => {}
    }
    csv.flush();
    Ok(())
}

/// One timed write. Returns (status, body, send_ns, resp_ns).
async fn write(c: &reqwest::Client, s: &Signer, method: reqwest::Method, path: &str, query: &[(&str, String)], body: Option<&Value>) -> Result<(u16, Value, u64, u64)> {
    let mut req = c.request(method.clone(), format!("{TRADE}{path}")).query(query);
    if let Some(b) = body {
        req = req.json(b);
    }
    let send_ns = now_ns();
    let resp = s.apply(req, method.as_str(), path).send().await?;
    let status = resp.status().as_u16();
    let bytes = resp.bytes().await?;
    let resp_ns = now_ns();
    Ok((status, serde_json::from_slice(&bytes).unwrap_or(Value::Null), send_ns, resp_ns))
}

#[allow(clippy::too_many_arguments)]
async fn orders(out: &Path, series: String, pairs: usize, gap_s: f64, price: String, min_bid: f64, count: String, rest_ms: u64, h1: bool, key: Key) -> Result<()> {
    let signer = Arc::new(Signer::load(&key)?);
    if price.parse::<f64>()? > 0.02 || count.parse::<f64>()? > 1.0 {
        bail!("refusing a price above $0.02 or more than one contract: this probe only rests orders far from the touch");
    }
    let wscsv = Csv::open(out, "orders-ws", WS_HEADER)?;
    let csv = Csv::open(out, "orders", "pair,kind,ticker,client_order_id,order_id,trigger_ts_ms,trigger_recv_ns,send_ns,resp_ns,status,engine_ts_ms,version,error")?;
    let market = follow_market(series);
    let (tx, mut rx) = mpsc::unbounded_channel();
    tokio::spawn(ws_conn("external-api-ws.kalshi.com".into(), 0, vec!["orderbook_delta", "trade"], signer.clone(), market.clone(), wscsv.clone(), Some(tx)));
    tokio::spawn(ws_conn("user-ws.kalshi.com".into(), 0, vec!["user_orders"], signer.clone(), market.clone(), wscsv.clone(), None));
    let c = client(h1)?;
    let orders_path = format!("{API}/portfolio/events/orders");
    let version = if h1 { "h1" } else { "h2" };
    let run = std::process::id();
    tokio::time::sleep(Duration::from_secs(5)).await;

    let mut done = 0;
    let mut pair = 0;
    let mut rejected = 0;
    while done < pairs {
        pair += 1;
        let m = market.borrow().clone();
        let left = m.close_ns.saturating_sub(now_ns()) as f64 / 1e9;
        if m.ticker.is_empty() || left < 60.0 || m.yes_bid < min_bid {
            eprintln!("pair {pair}: skipped ({} closes in {left:.0}s, yes bid {})", m.ticker, m.yes_bid);
            tokio::time::sleep(Duration::from_secs(10)).await;
            continue;
        }
        // Warm the connection the way the engine would keep it warm, so the create is not the request that reconnects.
        let _ = c.get(format!("{TRADE}{API}/exchange/status")).send().await;
        tokio::time::sleep(Duration::from_millis(500)).await;
        while rx.try_recv().is_ok() {}
        // Fire on the next public book change in this market.
        let trigger = loop {
            match tokio::time::timeout(Duration::from_secs(30), rx.recv()).await {
                Ok(Some(e)) if e.kind == "orderbook_delta" && e.ticker == m.ticker && !e.own => break Some(e),
                Ok(Some(_)) => continue,
                _ => break None,
            }
        };
        let Some(trigger) = trigger else {
            eprintln!("pair {pair}: no book event in 30 s");
            continue;
        };
        let coid = format!("lat-{run}-{pair}");
        let body = json!({
            "ticker": m.ticker, "client_order_id": coid, "side": "bid", "count": count, "price": price,
            "time_in_force": "good_till_canceled", "self_trade_prevention_type": "taker_at_cross",
            "post_only": true, "exchange_index": m.exchange_index,
        });
        let (status, v, send_ns, resp_ns) = match write(&c, &signer, reqwest::Method::POST, &orders_path, &[], Some(&body)).await {
            Ok(r) => r,
            Err(e) => {
                // The order may or may not exist: stop rather than leave something resting unseen.
                csv.flush();
                bail!("pair {pair}: create failed without a response ({e:#}); check for a resting order with client_order_id {coid}");
            }
        };
        let order_id = v["order_id"].as_str().unwrap_or("").to_string();
        let err = v["error"]["code"].as_str().unwrap_or("");
        csv.row(format_args!("{pair},create,{},{coid},{order_id},{},{},{send_ns},{resp_ns},{status},{},{version},{err}", m.ticker, trigger.ts_ms, trigger.recv_ns, v["ts_ms"].as_u64().unwrap_or(0)));
        if status != 201 || order_id.is_empty() {
            eprintln!("pair {pair}: create returned {status}: {v}");
            rejected += 1;
            if status == 401 || status == 403 || rejected >= 3 {
                csv.flush();
                bail!("stopping after rejected creates (last: {status} {})", v["error"]["code"]);
            }
            tokio::time::sleep(Duration::from_secs_f64(gap_s)).await;
            continue;
        }
        if v["fill_count"].as_str().is_some_and(|f| f.parse::<f64>().unwrap_or(0.0) > 0.0) {
            eprintln!("pair {pair}: FILLED {v}");
        }
        tokio::time::sleep(Duration::from_millis(rest_ms)).await;
        let cancel_path = format!("{orders_path}/{order_id}");
        let mut cancelled = false;
        for attempt in 0..5 {
            match write(&c, &signer, reqwest::Method::DELETE, &cancel_path, &[("exchange_index", m.exchange_index.to_string()), ("market_ticker", m.ticker.clone())], None).await {
                Ok((status, v, send_ns, resp_ns)) => {
                    let err = v["error"]["code"].as_str().unwrap_or("");
                    csv.row(format_args!("{pair},cancel,{},{coid},{order_id},,,{send_ns},{resp_ns},{status},{},{version},{err}", m.ticker, v["ts_ms"].as_u64().unwrap_or(0)));
                    if status == 200 || status == 404 {
                        cancelled = true;
                        break;
                    }
                    eprintln!("pair {pair}: cancel attempt {attempt} returned {status}: {v}");
                }
                Err(e) => eprintln!("pair {pair}: cancel attempt {attempt}: {e:#}"),
            }
            tokio::time::sleep(Duration::from_millis(300)).await;
        }
        if !cancelled {
            csv.flush();
            bail!("pair {pair}: could not cancel order {order_id} in {}; cancel it by hand", m.ticker);
        }
        done += 1;
        rejected = 0;
        if done % 10 == 0 {
            eprintln!("{done}/{pairs} pairs");
        }
        tokio::select! {
            _ = tokio::time::sleep(Duration::from_secs_f64(gap_s)) => {}
            _ = tokio::signal::ctrl_c() => break,
        }
    }
    tokio::time::sleep(Duration::from_secs(2)).await;
    csv.flush();
    wscsv.flush();
    Ok(())
}

async fn coinbase(out: &Path, hours: f64) -> Result<()> {
    let csv = Csv::open(out, "coinbase", "recv_ns,feed,trade_id,trade_ns,msg_ns")?;
    let ns = |v: &Value| v.as_str().and_then(|s| chrono::DateTime::parse_from_rfc3339(s).ok()).and_then(|t| t.timestamp_nanos_opt()).unwrap_or(0);
    let feeds = [
        ("exchange", "wss://ws-feed.exchange.coinbase.com", json!({"type": "subscribe", "product_ids": ["BTC-USD"], "channels": ["matches"]})),
        ("advanced", "wss://advanced-trade-ws.coinbase.com", json!({"type": "subscribe", "product_ids": ["BTC-USD"], "channel": "market_trades"})),
    ];
    for (feed, url, sub) in feeds {
        let csv = csv.clone();
        tokio::spawn(async move {
            loop {
                let run = async {
                    let (mut ws, _) = tokio_tungstenite::connect_async(url).await?;
                    ws.send(Message::Text(sub.to_string().into())).await?;
                    eprintln!("{feed}: connected");
                    let mut first = true;
                    while let Some(m) = ws.next().await {
                        let recv_ns = now_ns();
                        let Message::Text(t) = m? else { continue };
                        let v: Value = serde_json::from_str(t.as_str())?;
                        if feed == "exchange" {
                            if v["type"] == "match" {
                                csv.row(format_args!("{recv_ns},{feed},{},{},", v["trade_id"], ns(&v["time"])));
                            } else if v["type"] == "error" {
                                eprintln!("{feed}: {t}");
                            }
                        } else if v["channel"] == "market_trades" {
                            for e in v["events"].as_array().into_iter().flatten() {
                                // The first event is a snapshot of old trades.
                                if e["type"] == "snapshot" || first {
                                    continue;
                                }
                                for tr in e["trades"].as_array().into_iter().flatten() {
                                    csv.row(format_args!("{recv_ns},{feed},{},{},{}", tr["trade_id"].as_str().unwrap_or(""), ns(&tr["time"]), ns(&v["timestamp"])));
                                }
                            }
                            first = false;
                        } else if v["type"] == "error" {
                            eprintln!("{feed}: {t}");
                        }
                    }
                    Ok::<(), anyhow::Error>(())
                };
                eprintln!("{feed}: {:?}; reconnecting", run.await);
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
        });
    }
    tokio::select! {
        _ = tokio::time::sleep(Duration::from_secs_f64(hours * 3600.0)) => {}
        _ = tokio::signal::ctrl_c() => {}
    }
    csv.flush();
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    rustls::crypto::ring::default_provider().install_default().map_err(|_| anyhow!("rustls provider"))?;
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Rtt { hosts, n } => rtt(&cli.out, hosts, n).await,
        Cmd::Http { url, n, interval_ms, h1, key } => http(&cli.out, url, n, interval_ms, h1, key).await,
        Cmd::Sign { key } => sign_bench(key),
        Cmd::Ws { host, conns, series, hours, key } => ws(&cli.out, host, conns, series, hours, key).await,
        Cmd::Orders { series, pairs, gap_s, price, min_bid, count, rest_ms, h1, key } => orders(&cli.out, series, pairs, gap_s, price, min_bid, count, rest_ms, h1, key).await,
        Cmd::Coinbase { hours } => coinbase(&cli.out, hours).await,
    }
}

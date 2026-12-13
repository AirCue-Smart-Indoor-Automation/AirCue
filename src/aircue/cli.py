"""AirCue CLI entrypoint."""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import pandas as pd
import typer
from rich.console import Console

from aircue.agent.bank import (
    build_message_bank,
    export_bank_for_review,
    ingest_reviewed_bank,
)
from aircue.audio.clips import build_all_clips, plan_voice_rerender, sync_clips_to_device
from aircue.audio.postprocess import postprocess_wav_for_pa
from aircue.audio.voicestudio import VoiceStudioClient, voicestudio_doctor_instructions
from aircue.benchmark.metrics import compute_metrics, compute_v2_metrics, select_winner
from aircue.benchmark.quota import QuotaManager
from aircue.benchmark.rating_sheets import generate_t1_rating_sheets
from aircue.benchmark.report import generate_benchmark_reports
from aircue.benchmark.runner import run_benchmark_suite, run_benchmark_v2
from aircue.config import load_config, load_yaml
from aircue.control.service import AirCueService
from aircue.control.sim_node import run_simulated_node
from aircue.data.cleaning import clean_dataframe
from aircue.data.inspect import inspect_dataset
from aircue.data.providers.open_meteo import fetch_open_meteo_city
from aircue.data.providers.open_meteo_weather import (
    attach_weather_to_dataframe,
    fetch_weather_for_range,
)
from aircue.data.providers.openaq import fetch_all_mp_openaq_stations
from aircue.data.store import load_latest_snapshot, save_snapshot
from aircue.data.synthetic import generate_synthetic_fixture
from aircue.llm.discovery import (
    discover_openrouter_models,
    resolve_benchmark_models,
    save_discovered_snapshot,
)
from aircue.replay.plots import plot_aqi_timeline
from aircue.replay.replay import run_historical_replay
from aircue.transport.sources import ApiPollSource, CsvReplaySource
from aircue.voice import VoiceRegistry, create_consent_record

app = typer.Typer(
    name="aircue",
    help="AirCue: Outdoor Air-Quality Voice Announcer & LLM Benchmark System",
    add_completion=False,
)

data_app = typer.Typer(help="Manage and inspect air-quality datasets")
weather_app = typer.Typer(help="Fetch and attach Open-Meteo weather data")
models_app = typer.Typer(help="Discover and snapshot LLM models")
benchmark_app = typer.Typer(help="Run and analyze LLM benchmarks")
clips_app = typer.Typer(help="Pregenerate and test audio clips")
tts_app = typer.Typer(help="Check and test TTS engines (VoiceStudio, Piper)")
voice_app = typer.Typer(help="Enroll, test, activate, delete, and audit cloned voices")
agent_app = typer.Typer(help="Voice agent and pre-generated message bank")
agent_bank_app = typer.Typer(help="Build, export, and ingest reviewed message bank")
agent_app.add_typer(agent_bank_app, name="bank")

app.add_typer(data_app, name="data")
app.add_typer(weather_app, name="weather")
app.add_typer(models_app, name="models")
app.add_typer(benchmark_app, name="benchmark")
app.add_typer(clips_app, name="clips")
app.add_typer(tts_app, name="tts")
app.add_typer(voice_app, name="voice")
app.add_typer(agent_app, name="agent")

assistant_app = typer.Typer(help="Offline classroom assistant: voice/app control of radio appliances")
app.add_typer(assistant_app, name="assistant")


@assistant_app.command("say")
def assistant_say(
    text: str = typer.Argument(..., help="What the user says, e.g. 'hey aircue turn on the fan'"),
    config: Path = typer.Option(Path("configs/assistant.yaml"), help="Assistant config"),
    aqi_level: int = typer.Option(0, help="Outdoor AQI level (0-5); 2+ blocks opening windows"),
    source: str = typer.Option("voice", help="voice or app"),
) -> None:
    """Run one command through the agent (simulated radio unless configured otherwise)."""
    from aircue.assistant import build_agent

    agent = build_agent(config)
    agent.update_outdoor(aqi_level)
    if source == "voice":
        reply, _ = agent.listen(text.encode("utf-8"), _text_stt())
    else:
        reply = agent.handle_text(text, source=source)
    Console().print(f"[bold]{reply.status}[/bold]: {reply.text}")
    if reply.frame:
        Console().print(f"radio frame: {reply.frame!r}")


def _text_stt():  # noqa: ANN202
    from aircue.assistant.agent import TextSTT

    return TextSTT()


@assistant_app.command("devices")
def assistant_devices(config: Path = typer.Option(Path("configs/assistant.yaml"))) -> None:
    """List configured appliances and their radio codes."""
    from aircue.assistant import build_agent

    for row in build_agent(config).registry.snapshot():
        Console().print(f"{row['device_id']:<14}{row['kind']:<10}{row['room']:<14}code={row['radio_code']}")


@assistant_app.command("serve-ble")
def assistant_serve_ble(
    config: Path = typer.Option(Path("configs/assistant.yaml")),
    mtu: int = typer.Option(185, help="ATT MTU to assume for reply chunking"),
    sensor_port: str = typer.Option("", help="ESP32 serial port (e.g. /dev/ttyUSB1); also records sensors and runs comfort goals"),
    sensor_baud: int = typer.Option(115200),
) -> None:
    """Advertise over Bluetooth LE for the phone app. Needs `pip install bless` and a BlueZ device."""
    import threading

    from aircue.assistant import build_agent
    from aircue.assistant.ble_server import serve_ble
    from aircue.assistant.runtime import Runtime, run_serial
    from aircue.assistant.service import AssistantService

    agent = build_agent(config)
    if sensor_port:
        stop = threading.Event()
        runtime = Runtime(agent)
        threading.Thread(
            target=run_serial, args=(sensor_port, sensor_baud, runtime, stop.is_set), daemon=True
        ).start()
    asyncio.run(serve_ble(AssistantService(agent), agent.persona.name, mtu))


@assistant_app.command("sim-sensors")
def assistant_sim_sensors(
    config: Path = typer.Option(Path("configs/assistant.yaml")),
    hours: int = typer.Option(24, help="Hours of synthetic history to generate"),
    seed: int = typer.Option(1),
) -> None:
    """Fill the sensor database with synthetic DHT11/MQ135 data (demo and testing only)."""
    import math
    import random
    from datetime import UTC, datetime, timedelta

    from aircue.assistant import build_agent
    from aircue.assistant.sensors import Reading

    rng = random.Random(seed)
    store = build_agent(config).comfort.store
    now = datetime.now(UTC)
    for i in range(hours * 12):  # one sample every 5 minutes
        ts = now - timedelta(minutes=5 * (hours * 12 - i))
        h = (ts.hour + 5.5) % 24  # rough local hour
        temp = round(27 + 4 * math.sin((h - 9) / 24 * 2 * math.pi) + rng.uniform(-0.5, 0.5))
        gas = int(600 + (250 if 9 <= h <= 15 else 0) + rng.uniform(-40, 40))
        store.record(Reading(ts, float(temp), round(55 + rng.uniform(-5, 5)), gas))
    Console().print(f"{store.count()} readings in the sensor database")


@assistant_app.command("sensors")
def assistant_sensors(config: Path = typer.Option(Path("configs/assistant.yaml"))) -> None:
    """Print the latest readings, trends and room baseline."""
    from aircue.assistant import build_agent

    Console().print_json(json.dumps(build_agent(config).comfort.store.summary()))


def _enrich_dataframe_with_weather(df: pd.DataFrame, console: Console) -> pd.DataFrame:
    """Fetch Open-Meteo Archive + Forecast weather per location and attach to df."""
    if df.empty:
        return df

    weather_by_loc: dict[str, dict[str, dict]] = {}
    grouped = df.groupby("location")
    total_locs = len(grouped)
    for idx, (loc, grp) in enumerate(grouped, 1):
        lat = float(grp["lat"].dropna().iloc[0])
        lon = float(grp["lon"].dropna().iloc[0])
        min_d = str(grp["timestamp"].min())[:10]
        max_d = str(grp["timestamp"].max())[:10]
        console.print(f"  [{idx}/{total_locs}] Weather for [cyan]{loc}[/cyan] ({min_d} .. {max_d})...")
        weather_by_loc[str(loc)] = fetch_weather_for_range(lat, lon, min_d, max_d)
        time.sleep(0.15)

    return attach_weather_to_dataframe(df, weather_by_loc)


@weather_app.command("fetch")
def weather_fetch(
    snapshot_csv: str = typer.Option("", "--file", "-f", help="Snapshot CSV to enrich (defaults to latest)"),
) -> None:
    """Fetch Open-Meteo weather (Archive + Forecast) and attach to snapshot."""
    console = Console()
    df = pd.read_csv(snapshot_csv) if snapshot_csv else load_latest_snapshot()
    console.print(f"[cyan]Enriching {len(df):,} rows across {df['location'].nunique()} locations with Open-Meteo weather...[/cyan]")
    enriched = _enrich_dataframe_with_weather(df, console)
    csv_path, manifest_path = save_snapshot(enriched)
    console.print(f"[green]Weather-enriched snapshot saved:[/green] {csv_path}")
    console.print(f"[green]Manifest:[/green] {manifest_path}")


@data_app.command("fetch")
def data_fetch(
    past_days: int = typer.Option(92, "--past-days", "-d", help="Historical days (max 92)"),
    config_file: str = typer.Option("configs/locations.yaml", "--locations", "-l"),
    include_openaq: bool = typer.Option(True, "--openaq/--no-openaq", help="Fetch OpenAQ physical station data"),
    include_weather: bool = typer.Option(True, "--weather/--no-weather", help="Attach Open-Meteo weather data"),
) -> None:
    """Fetch air-quality data from keyless Open-Meteo API and OpenAQ physical monitoring stations."""
    console = Console()
    loc_data = load_yaml(config_file)
    locations = loc_data.get("locations", {})
    if not locations:
        console.print("[red]No locations found in configuration.[/red]")
        raise typer.Exit(code=1)

    all_rows = []
    for loc_key, info in locations.items():
        name = info.get("name", loc_key)
        lat = info.get("latitude")
        lon = info.get("longitude")
        tz = info.get("timezone", "Asia/Kolkata")
        console.print(f"Fetching {past_days} days for [cyan]{name}[/cyan] ({lat}, {lon})...")
        try:
            rows = fetch_open_meteo_city(lat, lon, name, past_days=past_days, tz=tz)
            all_rows.extend(rows)
            console.print(f"  Fetched {len(rows)} hourly records for {name}.")
            time.sleep(0.3)  # Respect rate limits
        except Exception as e:
            console.print(f"[red]Error fetching {name}: {e}[/red]")

    if include_openaq:
        console.print("[bold green]Fetching real OpenAQ physical locality stations across Madhya Pradesh...[/bold green]")
        try:
            openaq_rows = fetch_all_mp_openaq_stations()
            if openaq_rows:
                console.print(f"  [green]Fetched {len(openaq_rows):,} physical station hourly observations from OpenAQ.[/green]")
                all_rows.extend(openaq_rows)
            else:
                console.print("  [yellow]No OpenAQ rows returned (check OPENAQ_API_KEY); preserving existing measured_station rows if available.[/yellow]")
                try:
                    prev_df = load_latest_snapshot()
                    if "dataset_kind" in prev_df.columns:
                        station_df = prev_df[prev_df["dataset_kind"] == "measured_station"]
                        if not station_df.empty:
                            console.print(f"  [green]Preserved {len(station_df):,} measured_station rows from previous snapshot.[/green]")
                            all_rows.extend(station_df.to_dict(orient="records"))
                except Exception:
                    pass
        except Exception as e:
            console.print(f"[yellow]OpenAQ station fetch warning: {e}[/yellow]")

    df = pd.DataFrame(all_rows)
    cleaned_df = clean_dataframe(df)
    if include_weather:
        console.print("[cyan]Attaching Open-Meteo weather (Archive + Forecast)...[/cyan]")
        cleaned_df = _enrich_dataframe_with_weather(cleaned_df, console)
    csv_path, manifest_path = save_snapshot(cleaned_df)
    console.print(f"[green]Snapshot saved successfully:[/green] {csv_path}")
    console.print(f"[green]Manifest:[/green] {manifest_path}")


@data_app.command("update")
def data_update(
    past_days: int = typer.Option(7, "--past-days", "-d", help="Past days to append/sync"),
    config_file: str = typer.Option("configs/locations.yaml", "--locations", "-l"),
    include_openaq: bool = typer.Option(True, "--openaq/--no-openaq", help="Fetch OpenAQ physical station data"),
) -> None:
    """Incrementally update dataset with recent days and deduplicate."""
    console = Console()
    try:
        existing_df = load_latest_snapshot()
    except Exception:
        existing_df = pd.DataFrame()

    loc_data = load_yaml(config_file)
    locations = loc_data.get("locations", {})
    new_rows = []
    for loc_key, info in locations.items():
        name = info.get("name", loc_key)
        lat = info.get("latitude")
        lon = info.get("longitude")
        tz = info.get("timezone", "Asia/Kolkata")
        console.print(f"Updating recent data for {name}...")
        try:
            rows = fetch_open_meteo_city(lat, lon, name, past_days=past_days, tz=tz)
            new_rows.extend(rows)
            time.sleep(0.3)
        except Exception as e:
            console.print(f"[yellow]Warning: {name} update failed: {e}[/yellow]")

    if include_openaq:
        console.print("[bold green]Updating OpenAQ physical station data across Madhya Pradesh...[/bold green]")
        try:
            openaq_rows = fetch_all_mp_openaq_stations()
            if openaq_rows:
                console.print(f"  [green]Fetched {len(openaq_rows):,} physical station records.[/green]")
                new_rows.extend(openaq_rows)
        except Exception as e:
            console.print(f"[yellow]OpenAQ update warning: {e}[/yellow]")

    combined_df = pd.concat([existing_df, pd.DataFrame(new_rows)], ignore_index=True)
    cleaned = clean_dataframe(combined_df)
    csv_path, manifest_path = save_snapshot(cleaned)
    console.print(f"[green]Dataset updated. Total rows: {len(cleaned):,}[/green]")


@data_app.command("inspect")
def data_inspect(
    snapshot_csv: str = typer.Option("", "--file", "-f", help="Specific CSV snapshot to inspect"),
) -> None:
    """Inspect and print summary EDA statistics of latest snapshot."""
    if snapshot_csv:
        df = pd.read_csv(snapshot_csv)
    else:
        df = load_latest_snapshot()
    inspect_dataset(df)


@data_app.command("sample")
def data_sample() -> None:
    """Generate small synthetic fixture for CI."""
    p = generate_synthetic_fixture()
    typer.echo(f"Generated sample fixture: {p}")


@models_app.command("discover")
def models_discover(
    config_file: str = typer.Option("configs/benchmark.yaml", "--config", "-c"),
) -> None:
    """Discover available models on OpenRouter, filter by ADR-003 rules, and save snapshot."""
    console = Console()
    cfg = load_yaml(config_file)
    sel = cfg.get("selection", {})
    preferred = sel.get("preferred_families", ["deepseek", "moonshotai"])
    min_models = sel.get("min_models", 4)
    allow_paid = sel.get("allow_paid_preferred", False)

    console.print("[cyan]Querying OpenRouter API for available models...[/cyan]")
    raw_models = discover_openrouter_models()
    if not raw_models:
        console.print("[yellow]Could not reach live OpenRouter or no key provided; using fallback directory.[/yellow]")

    resolved = resolve_benchmark_models(
        raw_models,
        preferred_families=preferred,
        min_models=min_models,
        allow_paid_preferred=allow_paid,
    )

    console.print(f"[bold green]Resolved {len(resolved)} benchmark candidate models:[/bold green]")
    for m in resolved:
        pricing = m.get("pricing", {})
        p_cost = pricing.get("prompt", 0)
        c_cost = pricing.get("completion", 0)
        console.print(f" - [bold]{m.get('id')}[/bold] (Context: {m.get('context_length')}, Cost: {p_cost}/{c_cost})")

    # Check if preferred families are present
    has_preferred = any(any(fam in m.get("id", "").lower() for fam in preferred) for m in resolved)
    if not has_preferred:
        console.print(
            "\n[yellow]Notice: Neither DeepSeek nor Moonshot/Kimi currently have free models on OpenRouter.\n"
            "Benchmarking will proceed on established open-weight models (Google Gemma, NVIDIA Nemotron).\n"
            "To evaluate DeepSeek and Kimi, enable 'allow_paid_preferred: true' in configs/benchmark.yaml\n"
            "or configure direct provider API keys (DEEPSEEK_API_KEY / MOONSHOT_API_KEY).[/yellow]"
        )

    out_path = save_discovered_snapshot(resolved)
    console.print(f"\n[green]Saved discovered model snapshot:[/green] {out_path}")


@benchmark_app.command("plan")
def benchmark_plan(
    config_file: str = typer.Option("configs/benchmark.yaml", "--config", "-c"),
) -> None:
    """Calculate total benchmark requests and estimated run days under daily quota."""
    console = Console()
    cfg = load_yaml(config_file)
    quota_cfg = cfg.get("quota", {})
    budget = quota_cfg.get("daily_request_budget", 180)
    tasks_cfg = cfg.get("tasks", {})
    t1_samples = tasks_cfg.get("task1_generation", {}).get("samples_per_model", 160)
    t2_samples = tasks_cfg.get("task2_decision", {}).get("samples_per_model", 100)
    num_models = cfg.get("selection", {}).get("min_models", 4)

    total_per_model = t1_samples + t2_samples
    total_calls = total_per_model * num_models
    days_needed = (total_calls + budget - 1) // budget

    qm = QuotaManager(daily_budget=budget)
    calls_today = qm.get_calls_today()
    remaining_today = qm.remaining_today()

    console.print("[bold green]AirCue Benchmark Execution Plan[/bold green]")
    console.print(f"Target Models: {num_models}")
    console.print(f"Task 1 (Generation) samples per model: {t1_samples}")
    console.print(f"Task 2 (Decision) samples per model: {t2_samples}")
    console.print(f"Total calls per model: {total_per_model}")
    console.print(f"Total benchmark API calls: [bold]{total_calls}[/bold]")
    console.print(f"Configured Daily Request Budget: [bold]{budget}[/bold]")
    console.print(f"Calls made today (UTC): {calls_today} (Remaining: {remaining_today})")
    console.print(f"Projected Run Duration: [bold yellow]{days_needed} days[/bold yellow] under free-tier quota.")
    console.print(
        "[dim]Note: A one-time $10 OpenRouter top-up reportedly raises the daily limit to ~1,000/day,\n"
        "allowing the entire benchmark to finish in a single day.[/dim]"
    )


@benchmark_app.command("run")
def benchmark_run(
    mock: bool = typer.Option(False, "--mock", help="Run with deterministic mock client (offline)"),
    limit: int | None = typer.Option(None, "--limit", "-n", help="Cap samples per task for quick run"),
) -> None:
    """Run benchmark evaluation suite."""
    console = Console()
    console.print(f"[bold cyan]Starting AirCue Benchmark Suite (Mock={mock}, Limit={limit})...[/bold cyan]")
    results = asyncio.run(run_benchmark_suite(use_mock=mock, limit=limit))
    console.print(f"[bold green]Benchmark run complete. Processed {len(results)} items.[/bold green]")
    console.print("Reports generated into 'results/report/' and 'paper/tables/'.")


@benchmark_app.command("report")
def benchmark_report(
    raw_log: str = typer.Option("results/raw/latest_run.jsonl", "--raw-log", "-r"),
) -> None:
    """Generate reports and publication tables from raw benchmark run log."""
    console = Console()
    raw_path = Path(raw_log)
    if not raw_path.exists():
        console.print(f"[red]Raw log file '{raw_log}' not found. Run benchmark first.[/red]")
        raise typer.Exit(code=1)

    raw_results = []
    with open(raw_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                raw_results.append(json.loads(line))

    metrics = compute_metrics(raw_results)
    generate_benchmark_reports(raw_results, metrics)
    console.print(f"[green]Successfully generated reports from {len(raw_results)} records.[/green]")


@benchmark_app.command("v2")
def benchmark_v2(
    mock: bool = typer.Option(False, "--mock", help="Run with deterministic mock client (offline)"),
    limit: int | None = typer.Option(None, "--limit", "-n", help="Cap scenarios per model"),
    raw_log: str = typer.Option("results/raw/latest_v2_run.jsonl", "--raw-log", "-r"),
) -> None:
    """Run Benchmark V2 (T1 scenario advisory + T2 advice reasoning + T3 reliability)."""
    console = Console()
    console.print(f"[bold cyan]Starting AirCue Benchmark V2 (Mock={mock}, Limit={limit})...[/bold cyan]")
    raw, v2_metrics = asyncio.run(run_benchmark_v2(use_mock=mock, limit=limit, raw_log_path=raw_log))
    console.print(f"[bold green]Benchmark V2 complete.[/bold green] Records: {len(raw)}, Models: {len(v2_metrics)}")
    winner = select_winner(v2_metrics)
    if winner:
        console.print(
            f"Winner: [bold]{winner['model']}[/bold] "
            f"(pass_rate={winner['overall_pass_rate']:.1%}, "
            f"advice_recall={winner['advice_coverage_recall']:.1%}, "
            f"p95={winner['p95_latency_s']:.2f}s)"
        )


@benchmark_app.command("winner")
def benchmark_winner(
    raw_log: str = typer.Option("results/raw/latest_v2_run.jsonl", "--raw-log", "-r"),
    latency_budget: float = typer.Option(2.0, "--budget", "-b", help="Max p95 latency budget in seconds"),
) -> None:
    """Print the best model by T1 advice-coverage pass rate under the latency budget."""
    console = Console()
    p = Path(raw_log)
    if not p.exists():
        console.print(f"[red]V2 log '{raw_log}' not found. Run 'aircue benchmark v2' first.[/red]")
        raise typer.Exit(code=1)

    rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    v2_metrics = compute_v2_metrics(rows)
    w = select_winner(v2_metrics, latency_budget_s=latency_budget)
    if w is None:
        console.print("[yellow]No T1 results available to select a winner.[/yellow]")
        raise typer.Exit(code=1)
    console.print(json.dumps(w, indent=2))


@benchmark_app.command("rating-sheets")
def benchmark_rating_sheets(
    raw_log: str = typer.Option("results/raw/latest_v2_run.jsonl", "--raw-log", "-r"),
    out_dir: str = typer.Option("results/human_eval", "--out-dir", "-o"),
) -> None:
    """Generate blinded English and Hindi T1 human-evaluation rating sheets."""
    console = Console()
    paths = generate_t1_rating_sheets(raw_log_path=raw_log, out_dir=out_dir)
    for p in paths:
        console.print(f"[green]Generated rating sheet:[/green] {p}")


@app.callback()
def main() -> None:
    """AirCue: Event-driven outdoor school voice alert system."""


@clips_app.command("build")
def clips_build(
    output_dir: str = typer.Option("clips", "--output-dir", "-o", help="Target audio directory"),
    backend: str = typer.Option("beep", "--backend", "-b", help="TTS backend: voicestudio, piper, gtts, or beep"),
    tts: str = typer.Option("", "--tts", help="Alias for --backend (e.g. voicestudio)"),
    voice: str = typer.Option("", "--voice", help="Enrolled voice_id from data/voices/voices.json"),
    bank_path: str = typer.Option("data/message_bank.jsonl", "--bank", help="Message bank JSONL path"),
    require_reviewed: bool = typer.Option(False, "--require-reviewed", help="Only render reviewed bank entries"),
    force: bool = typer.Option(False, "--force", "-f", help="Force rebuild existing clips"),
    config_file: str = typer.Option("configs/aircue.yaml", "--config", "-c"),
) -> None:
    """Pregenerate PA-processed audio clips for message bank and templates."""
    chosen_backend = tts.strip() or backend
    cfg = load_config(config_file)
    vs_cfg = cfg.tts.voicestudio
    per_lang: dict[str, str] | None = None
    active_vs_voice = vs_cfg.voice

    if voice.strip():
        reg = VoiceRegistry().list_voices()
        vdata = reg.get("voices", {}).get(voice.strip())
        if not vdata:
            typer.echo(f"Voice '{voice}' not found in data/voices/voices.json.", err=True)
            raise typer.Exit(code=1)
        active_vs_voice = vdata["profile_id"]
        per_lang = {"en": active_vs_voice, "hi": active_vs_voice}
        plan = plan_voice_rerender(bank_path, require_reviewed=require_reviewed)
        typer.echo(f"Plan: {plan['clip_count']} clips (~{plan['estimated_seconds']}s estimated)")

    vs_client = VoiceStudioClient(
        base_url=vs_cfg.base_url,
        model=vs_cfg.model,
        voice=active_vs_voice,
        language_map=vs_cfg.language_map,
        timeout=vs_cfg.timeout,
    )
    chain = [chosen_backend] + [b for b in cfg.tts.fallback_chain if b != chosen_backend]
    typer.echo(f"Building audio clips using backend '{chosen_backend}' into '{output_dir}'...")

    def _on_progress(idx: int, total: int, clip_id: str, eta: float) -> None:
        if idx == total or idx % 25 == 0:
            typer.echo(f"  [{idx}/{total}] {clip_id} (ETA ~{eta:.1f}s)")

    manifest = build_all_clips(
        output_dir=output_dir,
        backend=chosen_backend,
        force=force,
        bank_path=bank_path,
        require_reviewed=require_reviewed,
        voicestudio_client=vs_client,
        fallback_chain=chain,
        per_language_voice=per_lang,
        progress_callback=_on_progress,
    )
    typer.echo(f"Successfully generated/verified {manifest.get('total_clips', 0)} audio clips.")


@clips_app.command("sync")
def clips_sync(
    target: str = typer.Option(..., "--target", "-t", help="rsync dest (pi@aircue.local:/opt/aircue/clips/) or http://host:port"),
    clips_dir: str = typer.Option("clips", "--clips-dir", help="Local clips directory"),
    method: str = typer.Option("rsync", "--method", "-m", help="Sync method: rsync or http"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview sync without transferring files"),
) -> None:
    """Push pre-rendered clips and manifest.json to the edge device."""
    res = sync_clips_to_device(clips_dir=clips_dir, target=target, method=method, dry_run=dry_run)
    typer.echo(json.dumps(res, indent=2))


@voice_app.command("enroll")
def voice_enroll(
    name: str = typer.Option(..., "--name", help="Speaker's full name"),
    clip1: str = typer.Option(..., "--clip1", help="Spoken consent clip path"),
    clip2: str = typer.Option(..., "--clip2", help="English passage clip path"),
    clip3: str = typer.Option("", "--clip3", help="Optional Hindi passage clip path"),
    device_id: str = typer.Option("aircue-hub-01", "--device-id"),
    adult_own_voice: bool = typer.Option(False, "--adult-own-voice", help="Confirm: I am an adult and this is my own voice"),
    consent_checkbox: bool = typer.Option(False, "--consent", help="Explicit consent confirmation"),
    config_file: str = typer.Option("configs/aircue.yaml", "--config", "-c"),
) -> None:
    """Enroll a speaker's own voice into local VoiceStudio with consent and quality gates."""
    cfg = load_config(config_file)
    vs_cfg = cfg.tts.voicestudio
    client = VoiceStudioClient(base_url=vs_cfg.base_url, model=vs_cfg.model, timeout=vs_cfg.timeout)
    consent = create_consent_record(
        speaker_name=name,
        device_id=device_id,
        explicit_checkbox=consent_checkbox,
        adult_own_voice_confirmed=adult_own_voice,
    )
    entry = VoiceRegistry().enroll_voice(
        consent=consent,
        clip1_consent_path=clip1,
        clip2_en_path=clip2,
        clip3_hi_path=clip3 or None,
        client=client,
    )
    typer.echo(json.dumps(entry.to_dict(), indent=2))


@voice_app.command("list")
def voice_list() -> None:
    """List enrolled voices and active per-language mapping."""
    typer.echo(json.dumps(VoiceRegistry().list_voices(), indent=2))


@voice_app.command("test")
def voice_test(
    voice_id: str = typer.Argument(..., help="Enrolled voice_id"),
    config_file: str = typer.Option("configs/aircue.yaml", "--config", "-c"),
) -> None:
    """Render EN/HI test phrases and compute transcription intelligibility scores."""
    cfg = load_config(config_file)
    vs_cfg = cfg.tts.voicestudio
    client = VoiceStudioClient(base_url=vs_cfg.base_url, model=vs_cfg.model, timeout=vs_cfg.timeout)
    res = VoiceRegistry().test_voice(voice_id, client=client)
    typer.echo(json.dumps(res, indent=2, ensure_ascii=False))


@voice_app.command("activate")
def voice_activate(
    voice_id: str = typer.Argument(..., help="Enrolled voice_id to activate"),
    en_voice: str = typer.Option("", "--en-voice", help="Override profile/voice for English"),
    hi_voice: str = typer.Option("", "--hi-voice", help="Override profile/voice for Hindi"),
) -> None:
    """Activate an enrolled voice in data/voices/voices.json."""
    res = VoiceRegistry().activate_voice(
        voice_id, en_voice=en_voice or None, hi_voice=hi_voice or None
    )
    typer.echo(json.dumps(res, indent=2))


@voice_app.command("delete")
def voice_delete(
    voice_id: str = typer.Argument(..., help="Enrolled voice_id to delete"),
    config_file: str = typer.Option("configs/aircue.yaml", "--config", "-c"),
) -> None:
    """Delete local voice record, clips, and VoiceStudio profile."""
    cfg = load_config(config_file)
    vs_cfg = cfg.tts.voicestudio
    client = VoiceStudioClient(base_url=vs_cfg.base_url, model=vs_cfg.model, timeout=vs_cfg.timeout)
    res = VoiceRegistry().delete_voice(voice_id, client=client)
    typer.echo(json.dumps(res, indent=2))


@voice_app.command("audit")
def voice_audit(limit: int = typer.Option(25, "--limit", "-n")) -> None:
    """Show recent voice enrollment, activation, and deletion audit events."""
    typer.echo(json.dumps(VoiceRegistry().read_audit_log(limit=limit), indent=2))


@app.command("web")
def web_server(
    host: str = typer.Option("0.0.0.0", "--host"),
    port: int = typer.Option(8443, "--port"),
    ssl_certfile: str = typer.Option("", "--ssl-certfile", help="Path to local HTTPS cert (e.g. mkcert)"),
    ssl_keyfile: str = typer.Option("", "--ssl-keyfile", help="Path to local HTTPS key"),
) -> None:
    """Run the AirCue FastAPI web/PWA backend."""
    import uvicorn

    from aircue.setup.web_api import create_app

    kwargs: dict[str, object] = {"host": host, "port": port}
    if ssl_certfile and ssl_keyfile:
        kwargs["ssl_certfile"] = ssl_certfile
        kwargs["ssl_keyfile"] = ssl_keyfile
    uvicorn.run(create_app(), **kwargs)  # type: ignore[arg-type]


@tts_app.command("doctor")
def tts_doctor(
    config_file: str = typer.Option("configs/aircue.yaml", "--config", "-c"),
    out_dir: str = typer.Option("results/tts_doctor", "--out-dir", "-o"),
) -> None:
    """Check local VoiceStudio API reachability, list voices/models, and render en/hi test phrases."""
    console = Console()
    cfg = load_config(config_file)
    vs_cfg = cfg.tts.voicestudio
    client = VoiceStudioClient(
        base_url=vs_cfg.base_url,
        model=vs_cfg.model,
        voice=vs_cfg.voice,
        language_map=vs_cfg.language_map,
        timeout=vs_cfg.timeout,
    )
    status = client.check_health()
    if not status.reachable:
        console.print(f"[yellow]VoiceStudio server is not reachable at {status.base_url}[/yellow]")
        console.print(f"  Error: {status.error}")
        console.print("\n[bold]How to fix:[/bold]\n" + voicestudio_doctor_instructions(status.base_url))
        return

    console.print(f"[green]VoiceStudio reachable:[/green] {status.base_url} (v{status.service_version or 'unknown'})")
    console.print(f"  Models/Engines ({len(status.models)}): {', '.join(status.models) or 'none listed'}")
    console.print(f"  Voices ({len(status.voices)}): {[v.get('name', v.get('id')) for v in status.voices[:10]]}")

    test_phrases = {
        "en": "Attention please: air quality is poor, so move sports and PT indoors.",
        "hi": "कृपया ध्यान दें: वायु खराब है, इसलिए खेल और पीटी भीतर स्थानांतरित करें।",
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for lang, phrase in test_phrases.items():
        wav_path = out / f"doctor_test_{lang}.wav"
        try:
            client.synthesize_wav(phrase, language=lang, output_path=wav_path)
            metrics = postprocess_wav_for_pa(wav_path, text=phrase)
            console.print(
                f"  [green]Rendered {lang}:[/green] {wav_path} "
                f"({metrics.duration_s}s, {metrics.sample_rate} Hz, RMS={metrics.rms_dbfs} dBFS)"
            )
        except Exception as exc:
            console.print(f"  [red]Failed {lang} render:[/red] {exc}")


@app.command("run")
def service_run(
    source: str = typer.Option("replay", "--source", "-s", help="Telemetry source: replay, api, or mqtt"),
    location: str = typer.Option("Indore", "--location", "-l", help="Location name"),
    speed: float = typer.Option(5.0, "--speed", help="Replay speed factor"),
    config_file: str = typer.Option("configs/aircue.yaml", "--config", "-c"),
) -> None:
    """Run AirCue speech alert service."""
    console = Console()
    cfg = load_config(config_file)
    console.print(f"[bold green]Starting AirCue Service[/bold green] (Site: {cfg.site.id}, Source: {source})")

    if source == "replay":
        try:
            snapshot_path = sorted(Path("data/snapshots").glob("aqi_snapshot_*.csv"))[-1]
        except Exception:
            snapshot_path = Path("data/sample/sample_aqi.csv")
        telemetry_source = CsvReplaySource(str(snapshot_path), location=location, speed=speed)
    elif source == "api":
        telemetry_source = ApiPollSource(lat=22.7196, lon=75.8577, location=location)
    else:
        # Default fallback to replay for local demo
        snapshot_path = sorted(Path("data/snapshots").glob("aqi_snapshot_*.csv"))[-1]
        telemetry_source = CsvReplaySource(str(snapshot_path), location=location, speed=speed)

    svc = AirCueService(config=cfg, source=telemetry_source)
    svc.run()


@app.command("sim-node")
def sim_node_cmd(
    site: str = typer.Option("indore_school_01", "--site", "-s"),
    interval: float = typer.Option(2.0, "--interval", "-i"),
    count: int = typer.Option(0, "--count", "-n", help="Number of telemetry packets to send (0 = infinite)"),
) -> None:
    """Run simulated outdoor sensor node publishing telemetry over MQTT."""
    run_simulated_node(site=site, interval_seconds=interval, count=count)


@app.command("replay")
def replay_cmd(
    location: str = typer.Option("Indore", "--location", "-l"),
) -> None:
    """Run state machine replay over dataset snapshot and analyze trigger cadence."""
    console = Console()
    snapshot_path = sorted(Path("data/snapshots").glob("aqi_snapshot_*.csv"))[-1]
    console.print(f"[bold cyan]Running Historical Replay for '{location}'...[/bold cyan]")
    res = run_historical_replay(snapshot_path, location=location)

    console.print(f"Total Spoken / Suppressed Events: [bold]{res['total_events']}[/bold]")
    console.print(f"Average Announcements / Day: [bold]{res['announcements_per_day']:.2f}[/bold]")
    console.print("Event breakdown:")
    for kind, count in res["event_counts"].items():
        console.print(f" - {kind}: {count}")

    plot_path = plot_aqi_timeline(snapshot_path, location=location)
    console.print(f"[green]Saved timeline plot:[/green] {plot_path}")


@app.command("tune")
def tune_cmd(
    location: str = typer.Option("Indore", "--location", "-l"),
) -> None:
    """Run parameter tuning grid over thresholds to evaluate cadence against target range."""
    console = Console()
    snapshot_path = sorted(Path("data/snapshots").glob("aqi_snapshot_*.csv"))[-1]
    console.print(f"[bold cyan]Tuning confirmation windows for '{location}'...[/bold cyan]")

    for confirm_sec in [1800, 3600, 7200]:
        cfg = load_config()
        cfg.trigger.confirm_seconds = confirm_sec
        res = run_historical_replay(snapshot_path, location=location, config=cfg)
        console.print(
            f"Confirm: {confirm_sec // 60}m -> Events: {res['total_events']}, "
            f"Per Day: {res['announcements_per_day']:.2f}"
        )


@app.command("web")
def web_cmd(
    port: int = typer.Option(5001, "--port", "-p", help="Port to run Node.js web server on"),
) -> None:
    """Launch full-fledged React & Node.js web application for AirCue."""
    import os
    import subprocess
    server_dir = Path(__file__).resolve().parent.parent.parent / "web" / "server"
    cmd = ["node", "index.js"]
    env = dict(os.environ)
    env["PORT"] = str(port)
    Console().print(f"[bold green]Starting AirCue React + Node.js Web Platform on http://localhost:{port}...[/bold green]")
    try:
        subprocess.run(cmd, cwd=str(server_dir), env=env)
    except KeyboardInterrupt:
        Console().print("\n[yellow]AirCue Web Platform stopped.[/yellow]")


@agent_bank_app.command("build")
def agent_bank_build(
    bank_path: str = typer.Option("data/message_bank.jsonl", "--output", "-o"),
    include_cold: bool = typer.Option(False, "--include-cold/--no-cold"),
) -> None:
    """Build the scenario message bank across the discretized scenario grid."""
    console = Console()
    bank = build_message_bank(bank_path, include_cold=include_cold)
    entries = bank.all_entries()
    reviewed = sum(1 for e in entries if e.get("reviewed"))
    console.print(f"[green]Built message bank ({len(entries)} entries, {reviewed} reviewed):[/green] {bank_path}")


@agent_bank_app.command("export")
def agent_bank_export(
    bank_path: str = typer.Option("data/message_bank.jsonl", "--bank", "-b"),
    out_dir: str = typer.Option("results/bank_review", "--out-dir", "-o"),
) -> None:
    """Export blinded English and Hindi review CSVs for human sign-off."""
    console = Console()
    paths = export_bank_for_review(bank_path=bank_path, out_dir=out_dir)
    for p in paths:
        console.print(f"[green]Exported review sheet:[/green] {p}")


@agent_bank_app.command("review")
def agent_bank_review(
    reviewed_csv: str = typer.Argument(..., help="Reviewed CSV file to ingest"),
    bank_path: str = typer.Option("data/message_bank.jsonl", "--bank", "-b"),
) -> None:
    """Ingest a human-reviewed CSV back into the message bank after re-validation."""
    console = Console()
    updated, rejected = ingest_reviewed_bank(reviewed_csv, bank_path=bank_path)
    console.print(f"[green]Ingested {updated} reviewed entries[/green] (rejected {rejected} failing validation).")


if __name__ == "__main__":
    app()

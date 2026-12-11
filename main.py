"""
Supply Chain Management AI Agent System  (ReAct Edition)

Usage:
    python main.py                   # interactive chat
    python main.py --query "..."     # single query
    python main.py --demo            # five built-in demo queries
    python main.py --react           # demo queries with full ReAct trace shown
    python main.py --rebuild-index   # force-rebuild the FAISS vector index
    python main.py --stats           # print session stats at the end
    python main.py --verbose         # enable debug logging
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from typing import Optional

# Force UTF-8 on Windows so multi-byte chars don't crash the codec
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# Make sure sibling packages are importable
sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv()

# ── Rich (optional) ──────────────────────────────────────────────────────────
try:
    from rich.console  import Console
    from rich.panel    import Panel
    from rich.table    import Table
    from rich.markdown import Markdown
    from rich.rule     import Rule
    from rich          import box
    RICH = True
except ImportError:
    RICH = False

from utils.error_handler import validate_environment, classify_error
from utils.groq_client   import GroqClient, GroqClientError
from rag.rag_pipeline    import RAGPipeline
from agents.orchestrator import Orchestrator, OrchestratorResponse
from agents.base_agent   import ReActTrace
from data.mock_data      import get_all_data

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────

def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.FileHandler("supply_chain_agent.log", encoding="utf-8"),
            logging.StreamHandler(sys.stderr) if verbose else logging.NullHandler(),
        ],
    )

# ─────────────────────────────────────────────────────────────────────────────
# Console helpers
# ─────────────────────────────────────────────────────────────────────────────

console = Console() if RICH else None


def _p(rich_text: str, plain_text: str = "") -> None:
    """Print using Rich when available, plain otherwise."""
    if RICH:
        console.print(rich_text)
    else:
        print(plain_text or rich_text)


def print_banner() -> None:
    if RICH:
        console.print(Panel.fit(
            "[bold cyan]Supply Chain Management AI Agent System[/bold cyan]"
            "  [dim cyan](ReAct Edition)[/dim cyan]\n"
            "[dim]Groq LLM  |  FAISS RAG  |  Multi-Agent ReAct Loop[/dim]",
            border_style="cyan",
        ))
    else:
        print("=" * 62)
        print("  Supply Chain Management AI Agent System (ReAct Edition)")
        print("  Groq LLM | FAISS RAG | Multi-Agent ReAct Loop")
        print("=" * 62)


def print_ok(msg: str) -> None:
    _p(f"[bold green]  OK[/bold green]  {msg}", f"  OK  {msg}")


def print_err(msg: str, hint: str = "") -> None:
    _p(f"\n[bold red]ERROR:[/bold red] {msg}", f"\nERROR: {msg}")
    if hint:
        _p(f"[yellow]Hint:[/yellow] {hint}", f"Hint: {hint}")


def print_info(msg: str) -> None:
    _p(f"[dim]{msg}[/dim]", msg)


# ─────────────────────────────────────────────────────────────────────────────
# ReAct trace renderer
# ─────────────────────────────────────────────────────────────────────────────

def print_react_trace(trace: ReActTrace) -> None:
    """Render the full Thought -> Action -> Observation chain."""
    if not trace or not trace.steps:
        return

    colour = {"answer": "green", "max_steps": "yellow", "error": "red"}.get(
        trace.terminated_by, "white"
    )

    if RICH:
        console.print(Rule(
            f"[bold]ReAct Trace  |  {trace.total_steps} step(s)  |  "
            f"[{colour}]terminated: {trace.terminated_by}[/{colour}][/bold]"
        ))
        for s in trace.steps:
            console.print(
                f"\n  [bold cyan]Step {s.step_number}[/bold cyan]  [dim]{s.timestamp}[/dim]"
            )
            if s.thought:
                console.print(
                    f"  [bold yellow]Thought    :[/bold yellow] [yellow]{s.thought}[/yellow]"
                )
            if s.action == "FINAL_ANSWER":
                console.print(
                    "  [bold green]Action     :[/bold green] [green]FINAL_ANSWER issued[/green]"
                )
            else:
                console.print(f"  [bold magenta]Action     :[/bold magenta] {s.action}")
                if s.action_input:
                    console.print(
                        f"  [bold magenta]ActionInput:[/bold magenta] "
                        f"[italic]{s.action_input[:120]}[/italic]"
                    )
                obs = s.observation[:220].replace("\n", " ")
                console.print(f"  [bold blue]Observation:[/bold blue] [dim]{obs}...[/dim]")
        console.print(Rule())
    else:
        print(f"\n{'='*60}")
        print(f"ReAct Trace | {trace.total_steps} step(s) | terminated: {trace.terminated_by}")
        print("=" * 60)
        for s in trace.steps:
            print(f"\n  Step {s.step_number}  [{s.timestamp}]")
            print(f"    Thought    : {s.thought}")
            if s.action == "FINAL_ANSWER":
                print("    Action     : FINAL_ANSWER issued")
            else:
                print(f"    Action     : {s.action}")
                print(f"    ActionInput: {s.action_input[:120]}")
                print(f"    Observation: {s.observation[:220]}...")
        print("=" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# Response renderer
# ─────────────────────────────────────────────────────────────────────────────

def print_response(result: OrchestratorResponse, show_trace: bool = False) -> None:
    trace = result.react_trace
    steps_txt = f"  Steps: {trace.total_steps}" if trace else ""
    term_txt  = f"  Term: {trace.terminated_by}"  if trace else ""

    if RICH:
        meta = (
            f"[cyan]Agents:[/cyan] {', '.join(result.agents_used) or 'none'}  "
            f"[cyan]Latency:[/cyan] {result.total_latency_ms:.0f}ms"
            f"{steps_txt}{term_txt}"
        )
        console.print(f"\n[dim]{meta}[/dim]")
        if show_trace and trace:
            print_react_trace(trace)
        if result.success:
            console.print(Panel(
                Markdown(result.final_answer),
                title="[bold green]AI Response[/bold green]",
                border_style="green",
                padding=(1, 2),
            ))
        else:
            console.print(Panel(
                result.final_answer,
                title="[bold red]Error[/bold red]",
                border_style="red",
            ))
    else:
        print(f"\n[Agents: {', '.join(result.agents_used)} | "
              f"{result.total_latency_ms:.0f}ms{steps_txt}{term_txt}]")
        if show_trace and trace:
            print_react_trace(trace)
        print("-" * 62)
        print(result.final_answer)
        print("-" * 62)


# ─────────────────────────────────────────────────────────────────────────────
# Stats renderer
# ─────────────────────────────────────────────────────────────────────────────

def print_stats(summary: dict) -> None:
    if not RICH:
        for k, v in summary.items():
            print(f"  {k}: {v}")
        return

    table = Table(title="Session Statistics", box=box.ROUNDED, border_style="cyan")
    table.add_column("Metric", style="cyan", no_wrap=True)
    table.add_column("Value",  style="white")

    table.add_row("Total Queries",    str(summary.get("queries", 0)))
    table.add_row("Successful",       str(summary.get("successful", 0)))
    table.add_row("Failed",           str(summary.get("failed", 0)))
    table.add_row("Avg Latency",      f"{summary.get('avg_latency_ms', 0):.0f} ms")
    table.add_row("Avg ReAct Steps",  str(summary.get("avg_react_steps", 0)))

    tc = summary.get("termination_counts", {})
    if tc:
        table.add_row(
            "Terminations",
            f"answer={tc.get('answer',0)}  "
            f"max_steps={tc.get('max_steps',0)}  "
            f"error={tc.get('error',0)}"
        )

    g = summary.get("groq_usage", {})
    table.add_row("Groq Requests",    str(g.get("total_requests", 0)))
    table.add_row("Prompt Tokens",    str(g.get("total_prompt_tokens", 0)))
    table.add_row("Completion Tokens",str(g.get("total_completion_tokens", 0)))
    table.add_row("Total Tokens",     str(g.get("total_tokens", 0)))

    ac = summary.get("agents_used_counts", {})
    if ac:
        table.add_row("Agent Usage", ", ".join(f"{a}:{c}" for a, c in ac.items()))

    console.print(table)


# ─────────────────────────────────────────────────────────────────────────────
# System bootstrap
# ─────────────────────────────────────────────────────────────────────────────

def initialise_system(rebuild_index: bool = False) -> Optional[Orchestrator]:
    errors = validate_environment()
    if errors:
        for e in errors:
            print_err(e)
        return None

    # Dataset
    _p("[cyan]Loading supply chain dataset...[/cyan]", "Loading dataset...")
    try:
        data = get_all_data()
    except Exception as e:
        info = classify_error(e)
        print_err(info.message, info.suggestion)
        return None
    print_ok(
        f"Dataset: {len(data['products'])} products, {len(data['suppliers'])} suppliers, "
        f"{len(data['inventory'])} inventory, {len(data['orders'])} orders, "
        f"{len(data['logistics'])} shipments."
    )

    # RAG pipeline
    _p("[cyan]Initialising RAG pipeline...[/cyan]", "Initialising RAG pipeline...")
    try:
        rag = RAGPipeline()
        rag.initialize(data, force_rebuild=rebuild_index)
    except Exception as e:
        info = classify_error(e)
        print_err(info.message, info.suggestion)
        return None
    print_ok(f"RAG: {rag.total_chunks} chunks indexed.")

    # Groq client
    try:
        groq_client = GroqClient()
    except (GroqClientError, Exception) as e:
        info = classify_error(e)
        print_err(info.message, info.suggestion)
        return None
    print_ok("Groq client connected.")

    # Orchestrator
    try:
        orchestrator = Orchestrator(groq_client, rag, data)
    except Exception as e:
        info = classify_error(e)
        print_err(info.message, info.suggestion)
        return None
    print_ok("ReAct Orchestrator ready.\n")
    return orchestrator


# ─────────────────────────────────────────────────────────────────────────────
# Demo queries
# ─────────────────────────────────────────────────────────────────────────────

DEMO_QUERIES = [
    "Which products are currently below their reorder point and need urgent restocking?",
    "What is the status of all delayed shipments and what actions should we take?",
    "Evaluate our supplier base and flag any high-risk suppliers.",
    "Give me a full KPI dashboard overview of our supply chain performance.",
    "We have critical sales order SO005 for aluminum and steel -- can we fulfil it?",
]


def run_demo(orchestrator: Orchestrator, show_trace: bool = False) -> None:
    if RICH:
        console.print(Rule("[bold yellow]Running Demo Queries[/bold yellow]"))
    else:
        print("\n" + "=" * 62 + "\nRUNNING DEMO QUERIES\n" + "=" * 62)

    for i, query in enumerate(DEMO_QUERIES, 1):
        if RICH:
            console.print(
                f"\n[bold white]Demo {i}/{len(DEMO_QUERIES)}:[/bold white] "
                f"[italic]{query}[/italic]"
            )
        else:
            print(f"\nDemo {i}: {query}")

        try:
            result = orchestrator.run(query)
            print_response(result, show_trace=show_trace)
        except KeyboardInterrupt:
            print_info("Demo interrupted.")
            break
        except Exception as e:
            info = classify_error(e)
            print_err(info.message, info.suggestion)


# ─────────────────────────────────────────────────────────────────────────────
# Interactive loop
# ─────────────────────────────────────────────────────────────────────────────

HELP_TEXT = """
Commands:
  /help    -- show this message
  /agents  -- list all agents
  /react   -- toggle ReAct trace display ON / OFF
  /stats   -- session stats (tokens, latency, ReAct steps)
  /clear   -- clear conversation history
  /demo    -- run built-in demo queries
  /exit    -- quit

Example queries:
  "Which items need reordering?"
  "Track shipment SHP005 and explain the delay"
  "Who are our riskiest suppliers?"
  "Give me the full KPI dashboard"
  "Can we fulfil sales order SO006?"
"""

AGENTS_TEXT = """
Agents:
  inventory  -- stock levels, reorder alerts, expiry, warehouse utilization
  supplier   -- reliability scores, lead times, risk assessment
  logistics  -- shipment tracking, delays, freight mode selection
  order      -- PO/SO status, fulfilment, priority escalation
  analytics  -- KPIs, cost analysis, performance benchmarking

Routing:
  The ReAct Orchestrator iterates Thought -> Action -> Observation
  until it issues a FINAL_ANSWER or reaches the step limit (6).
"""


def run_interactive(orchestrator: Orchestrator, show_trace: bool = False) -> None:
    _trace = show_trace   # local toggle

    if RICH:
        console.print(Panel(
            "[green]Ask any supply chain question below.[/green]\n"
            "[dim]Commands: /help  /agents  /react  /stats  /clear  /demo  /exit[/dim]\n"
            f"[dim]ReAct trace: {'ON' if _trace else 'OFF'}  (toggle with /react)[/dim]",
            title="[bold]ReAct Interactive Mode[/bold]",
            border_style="green",
        ))
    else:
        print("\nInteractive mode. /help for commands, /exit to quit.")
        print(f"ReAct trace: {'ON' if _trace else 'OFF'}  (toggle with /react)\n")

    while True:
        try:
            query = (console.input("\n[bold cyan]You >[/bold cyan] ")
                     if RICH else input("\nYou > ")).strip()
        except (KeyboardInterrupt, EOFError):
            print_info("Goodbye!")
            break

        if not query:
            continue

        cmd = query.lower()

        if cmd in ("/exit", "/quit", "exit", "quit"):
            print_info("Goodbye!")
            break

        if cmd == "/help":
            _p(Panel(HELP_TEXT, title="Help", border_style="cyan") if RICH else HELP_TEXT,
               HELP_TEXT)
            continue

        if cmd == "/agents":
            _p(Panel(AGENTS_TEXT, title="Agents", border_style="yellow") if RICH else AGENTS_TEXT,
               AGENTS_TEXT)
            continue

        if cmd == "/react":
            _trace = not _trace
            state = "ON" if _trace else "OFF"
            print_ok(f"ReAct trace display turned {state}.")
            continue

        if cmd == "/stats":
            print_stats(orchestrator.get_session_summary())
            continue

        if cmd == "/clear":
            orchestrator.clear_all_histories()
            print_ok("Conversation history cleared.")
            continue

        if cmd == "/demo":
            run_demo(orchestrator, show_trace=_trace)
            continue

        # Normal query
        try:
            if RICH:
                with console.status("[cyan]Reasoning...[/cyan]", spinner="dots"):
                    result = orchestrator.run(query)
            else:
                print("Processing...")
                result = orchestrator.run(query)
            print_response(result, show_trace=_trace)
        except KeyboardInterrupt:
            print_info("Query interrupted.")
        except Exception as e:
            info = classify_error(e)
            print_err(info.message, info.suggestion)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Supply Chain Management AI Agent System (ReAct Edition)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--query",         "-q", type=str, default=None,
                   help="Run a single query and exit.")
    p.add_argument("--demo",          action="store_true",
                   help="Run all five demo queries.")
    p.add_argument("--react",         action="store_true",
                   help="Show the full ReAct Thought/Action/Observation trace.")
    p.add_argument("--rebuild-index", action="store_true",
                   help="Force rebuild the FAISS vector index.")
    p.add_argument("--stats",         action="store_true",
                   help="Print session stats at the end.")
    p.add_argument("--verbose",       "-v", action="store_true",
                   help="Enable debug logging.")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> int:
    args = parse_args()
    setup_logging(verbose=args.verbose)
    print_banner()

    orc = initialise_system(rebuild_index=args.rebuild_index)
    if orc is None:
        print_err(
            "System failed to initialise.",
            "Run: pip install -r requirements.txt  and  check your .env file."
        )
        return 1

    try:
        if args.query:
            if RICH:
                console.print(f"\n[bold]Query:[/bold] {args.query}")
            else:
                print(f"\nQuery: {args.query}")
            result = orc.run(args.query)
            print_response(result, show_trace=args.react)
            if args.stats:
                print_stats(orc.get_session_summary())
            return 0 if result.success else 1

        if args.demo:
            run_demo(orc, show_trace=args.react)
            if args.stats:
                print_stats(orc.get_session_summary())
            return 0

        # Default: interactive mode
        run_interactive(orc, show_trace=args.react)
        if args.stats:
            print_stats(orc.get_session_summary())
        return 0

    except Exception as e:
        info = classify_error(e)
        print_err(info.message, info.suggestion)
        return 1


if __name__ == "__main__":
    sys.exit(main())

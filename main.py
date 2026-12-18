import os
import sqlite3
import sys
import time

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt

from fpl_bot import config
from fpl_bot.pipeline import vector_db, api, historical_data, historical_summary

console = Console()


def print_header():
    console.clear()
    console.print(Panel.fit(
        "[bold green]⚽ FPL AI Agent Manager[/bold green]\n"
        "[italic]DeepSeek R1 • FAISS • Live FPL Data[/italic]",
        style="green"
    ))


def run_etl_refresh():
    console.print("\n[bold cyan]🔄 Step 1: Refreshing Live Data (ETL)...[/bold cyan]")
    try:
        # We call the main function of your ETL script
        api.main()
        console.print("[bold green]✅ Data Refresh Complete![/bold green]")
    except Exception as e:
        console.print(f"[bold red]❌ ETL Failed:[/bold red] {e}")
        sys.exit(1)


def historical_tables_exist() -> bool:
    """True if the historical summary table (static, built once) exists and has rows."""
    if not os.path.exists(config.DB_NAME):
        return False
    # Rows, not just the table: a failed build can leave an empty one behind.
    with sqlite3.connect(config.DB_NAME) as conn:
        try:
            row = conn.execute(f"SELECT 1 FROM {config.DESTINATION_TABLE} LIMIT 1").fetchone()
        except sqlite3.OperationalError:  # no such table
            return False
    return row is not None


def run_historical_build():
    """Historical seasons never change, so only build them when missing."""
    if historical_tables_exist():
        console.print("\n[dim]📚 Historical tables already present; skipping.[/dim]")
        return

    console.print("\n[bold cyan]📚 Building Historical Tables (one-time)...[/bold cyan]")
    try:
        historical_data.main()
        historical_summary.main()
        console.print("[bold green]✅ Historical Tables Built![/bold green]")
    except Exception as e:
        console.print(f"[bold red]❌ Historical Build Failed:[/bold red] {e}")
        sys.exit(1)


def run_knowledge_build():
    console.print("\n[bold cyan]🧠 Step 2: Rebuilding Knowledge Base (RAG)...[/bold cyan]")
    try:
        vector_db.main()
        console.print("[bold green]✅ Vector Database Rebuilt![/bold green]")
    except Exception as e:
        console.print(f"[bold red]❌ RAG Build Failed:[/bold red] {e}")
        sys.exit(1)


def launch_assistant():
    console.print("\n[bold cyan]🤖 Step 3: Launching AI Assistant UI...[/bold cyan]")
    try:
        # Imported here, not at the top: the ETL's download workers re-import this module,
        # and each would otherwise load Gradio and build the whole UI.
        from fpl_bot import assistant

        # Load the heavy assets before the UI starts serving
        print("Initializing services...")
        assistant.FAISSService.get_instance()
        assistant.ModelService.get_instance()
        assistant.demo.launch(theme=assistant.THEME)
    except Exception as e:
        console.print(f"[bold red]❌ UI Launch Failed:[/bold red] {e}")


def main():
    while True:
        print_header()
        console.print("[1] [bold]Full Setup[/bold] (Refresh Data + Build DB + Launch UI)")
        console.print("[2] [bold]Refresh Data Only[/bold] (ETL + RAG Build)")
        console.print("[3] [bold]Launch UI Only[/bold] (Use existing data)")
        console.print("[4] Exit")

        choice = Prompt.ask("\nSelect an option", choices=["1", "2", "3", "4"], default="1")

        if choice == "1":
            run_etl_refresh()
            run_historical_build()
            run_knowledge_build()
            launch_assistant()
        elif choice == "2":
            run_etl_refresh()
            run_historical_build()
            run_knowledge_build()
            Prompt.ask("\nPress Enter to return to menu...")
        elif choice == "3":
            if not os.path.exists(config.FAISS_INDEX_PATH):
                console.print("[bold red]⚠️ Error:[/bold red] No Knowledge Base found. Please run Option 2 first.")
                time.sleep(2)
            else:
                launch_assistant()
        elif choice == "4":
            console.print("Goodbye! 👋")
            sys.exit(0)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)

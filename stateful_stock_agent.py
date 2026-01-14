#!/usr/bin/env python3
"""
Stateful Multi-Agent Stock Recommendation System with Checkpointing
Author: Sujith Somanunnithan

This script demonstrates LangGraph's state persistence, checkpointing, and resumable
workflow capabilities. Unlike multi_agent_demo.py, this version:
- Persists state to disk after each agent execution
- Can resume from any checkpoint after interruptions
- Provides error recovery capabilities
- Tracks explicit state with typed schema
- Supports session management

Example usage:
    # Start new session
    python stateful_stock_agent.py --query "NSE stock recommendations"

    # Resume from checkpoint
    python stateful_stock_agent.py --resume {run_id}

    # List all checkpoints
    python stateful_stock_agent.py --list
"""

import os
import sys
import json
import uuid
import asyncio
import argparse
from pathlib import Path
from datetime import datetime
from typing import TypedDict
from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.prebuilt import create_react_agent
from langchain.chat_models import init_chat_model

# Set console encoding to UTF-8 for Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8')

# Load environment variables
load_dotenv()


# ============================================================================
# STATE SCHEMA
# ============================================================================

class AgentState(TypedDict):
    """
    Explicit state schema for the stateful multi-agent system.

    This typed dictionary defines the complete state structure that persists
    across checkpoints, enabling resumable workflows and error recovery.
    """

    # Unique identifiers
    run_id: str                      # UUID for this execution
    session_name: str                # User-friendly session name

    # User input
    query: str                       # Original user query

    # Workflow tracking
    current_step: int                # Which step we're on (0-4)
    completed_agents: list[str]      # ["stock_finder", "market_data", ...]
    next_agent: str                  # "news_analyst" or None if complete

    # Agent results (accumulated)
    stock_recommendations: str       # From stock_finder_agent
    market_data_summary: str         # From market_data_agent
    news_analysis: str               # From news_analyst_agent
    trading_recommendation: str      # From price_recommender_agent

    # Metadata
    started_at: str                  # ISO timestamp
    last_checkpoint_at: str          # ISO timestamp
    status: str                      # "running", "completed", "failed"

    # Messages (for debugging/history)
    messages: list[dict]             # Full conversation history


# ============================================================================
# CHECKPOINT MANAGER
# ============================================================================

class CheckpointManager:
    """
    Manages state persistence and retrieval for checkpointing.

    Saves agent state to JSON files, allowing workflow resumption from any point.
    Each checkpoint is identified by a unique run_id.
    """

    def __init__(self, checkpoint_dir: str = "./checkpoints"):
        """
        Initialize checkpoint manager.

        Args:
            checkpoint_dir: Directory to store checkpoint files (created if needed)
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(exist_ok=True)

    def save_checkpoint(self, state: AgentState) -> None:
        """
        Save state to JSON file.

        Args:
            state: Current agent state to persist
        """
        # Convert messages to serializable format
        serializable_state = dict(state)
        serializable_state['messages'] = [
            {"role": msg.get("role", "unknown"), "content": str(msg.get("content", ""))}
            if isinstance(msg, dict)
            else {"role": getattr(msg, "type", "unknown"), "content": str(getattr(msg, "content", ""))}
            for msg in state['messages']
        ]

        filepath = self.checkpoint_dir / f"{state['run_id']}.json"
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(serializable_state, f, indent=2, ensure_ascii=False)
        print(f"✓ Checkpoint saved: {state['run_id']}")

    def load_checkpoint(self, run_id: str) -> AgentState:
        """
        Load state from JSON file.

        Args:
            run_id: Unique identifier for the checkpoint to load

        Returns:
            Restored agent state

        Raises:
            FileNotFoundError: If checkpoint doesn't exist
        """
        filepath = self.checkpoint_dir / f"{run_id}.json"
        if not filepath.exists():
            raise FileNotFoundError(f"Checkpoint not found: {run_id}")

        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)

    def list_checkpoints(self) -> list[dict]:
        """
        List all available checkpoints.

        Returns:
            List of checkpoint metadata dictionaries
        """
        checkpoints = []
        for file in sorted(self.checkpoint_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                with open(file, 'r', encoding='utf-8') as f:
                    state = json.load(f)
                    checkpoints.append({
                        "run_id": state["run_id"],
                        "session_name": state.get("session_name", "Unnamed"),
                        "status": state.get("status", "unknown"),
                        "step": state.get("current_step", 0),
                        "last_checkpoint": state.get("last_checkpoint_at", "unknown")
                    })
            except (json.JSONDecodeError, KeyError) as e:
                print(f"Warning: Skipping invalid checkpoint {file.name}: {e}")
                continue

        return checkpoints


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def create_initial_state(query: str, session_name: str = None) -> AgentState:
    """
    Create initial state for a new workflow execution.

    Args:
        query: User's stock recommendation query
        session_name: Optional friendly name for this session

    Returns:
        Initialized agent state
    """
    run_id = str(uuid.uuid4())
    if not session_name:
        session_name = f"session-{datetime.now().strftime('%Y%m%d-%H%M%S')}"

    return {
        # Identifiers
        "run_id": run_id,
        "session_name": session_name,

        # Input
        "query": query,

        # Workflow tracking
        "current_step": 0,
        "completed_agents": [],
        "next_agent": "stock_finder_agent",

        # Agent results (empty initially)
        "stock_recommendations": "",
        "market_data_summary": "",
        "news_analysis": "",
        "trading_recommendation": "",

        # Metadata
        "started_at": datetime.now().isoformat(),
        "last_checkpoint_at": datetime.now().isoformat(),
        "status": "running",

        # Messages
        "messages": [{"role": "user", "content": query}]
    }


async def run_agent_with_checkpoint(
    state: AgentState,
    agent_name: str,
    agent,
    checkpoint_manager: CheckpointManager
) -> AgentState:
    """
    Run an agent and checkpoint the result.

    This function:
    1. Updates state to mark agent as in-progress
    2. Executes agent with current state
    3. Extracts result and updates state
    4. Marks agent as completed
    5. Saves checkpoint
    6. Returns updated state

    Args:
        state: Current agent state
        agent_name: Name of the agent to run
        agent: LangGraph agent instance
        checkpoint_manager: Checkpoint manager for persistence

    Returns:
        Updated agent state after execution
    """

    print(f"\n{'='*80}")
    print(f"Running: {agent_name}")
    print(f"{'='*80}\n")

    # Update state before execution
    state["status"] = "running"
    state["last_checkpoint_at"] = datetime.now().isoformat()

    # Execute agent (using state's context)
    result = await agent.ainvoke({
        "messages": state["messages"]
    })

    # Extract and store result
    agent_response = result["messages"][-1].content

    # Update state based on agent type
    if agent_name == "stock_finder_agent":
        state["stock_recommendations"] = agent_response
        state["next_agent"] = "market_data_agent"
    elif agent_name == "market_data_agent":
        state["market_data_summary"] = agent_response
        state["next_agent"] = "news_analyst_agent"
    elif agent_name == "news_analyst_agent":
        state["news_analysis"] = agent_response
        state["next_agent"] = "price_recommender_agent"
    elif agent_name == "price_recommender_agent":
        state["trading_recommendation"] = agent_response
        state["next_agent"] = None  # Workflow complete

    # Mark completion
    state["completed_agents"].append(agent_name)
    state["current_step"] += 1

    # Convert and extend messages (handle LangChain message objects)
    for msg in result["messages"]:
        if isinstance(msg, dict):
            state["messages"].append(msg)
        else:
            state["messages"].append({
                "role": getattr(msg, "type", "unknown"),
                "content": str(getattr(msg, "content", ""))
            })

    # Save checkpoint
    checkpoint_manager.save_checkpoint(state)

    print(f"✓ {agent_name} completed (Step {state['current_step']}/4)")

    return state


# ============================================================================
# MAIN WORKFLOW ORCHESTRATOR
# ============================================================================

async def run_stateful_workflow(
    query: str = None,
    resume_from: str = None,
    session_name: str = None
) -> AgentState:
    """
    Main workflow with checkpointing and resumption.

    This orchestrates the four-agent workflow with full state persistence:
    1. Stock Finder - Identifies 2 promising NSE stocks
    2. Market Data - Gathers price, volume, indicators
    3. News Analyst - Searches and analyzes recent news
    4. Price Recommender - Provides buy/sell recommendations

    Args:
        query: New query (for fresh start)
        resume_from: run_id to resume from (for continuation)
        session_name: Friendly name for this session

    Returns:
        Final agent state after workflow completion
    """

    checkpoint_mgr = CheckpointManager()

    # Initialize or load state
    if resume_from:
        print(f"🔄 Resuming from checkpoint: {resume_from}")
        state = checkpoint_mgr.load_checkpoint(resume_from)
        print(f"📍 Resuming at step {state['current_step']}/4")
        print(f"✓ Already completed: {', '.join(state['completed_agents'])}")
    else:
        # Create new state
        state = create_initial_state(query, session_name)
        checkpoint_mgr.save_checkpoint(state)
        print(f"🆕 New session: {state['session_name']}")
        print(f"🆔 Run ID: {state['run_id']}")

    print(f"\n{'='*80}")
    print("Initializing agents...")
    print(f"{'='*80}")

    # Initialize MCP client and agents
    client = MultiServerMCPClient({
        "searxng": {
            "command": "python",
            "args": ["searxng_mcp_server.py"],
            "transport": "stdio",
        },
    })

    # Get tools from SearXNG
    tools = await client.get_tools()
    print(f"✓ Loaded {len(tools)} tools from SearXNG")

    # Initialize GPT-4o model
    model = init_chat_model(
        model="openai:gpt-4o",
        api_key=os.getenv("OPENAI_API_KEY")
    )
    print("✓ Initialized GPT-4o model")

    # Create all 4 agents
    agents = {
        "stock_finder_agent": create_react_agent(
            model,
            tools,
            prompt=(
                "You are a stock research analyst specializing in the Indian Stock Market (NSE). "
                "Your task is to select 2 promising, actively traded NSE-listed stocks for short term "
                "trading (buy/sell) based on recent performance, news buzz, volume or technical strength. "
                "Avoid penny stocks and illiquid companies. "
                "Output should include stock names, tickers, and brief reasoning for each choice. "
                "Respond in structured plain text format."
            ),
            name="stock_finder_agent"
        ),

        "market_data_agent": create_react_agent(
            model,
            tools,
            prompt=(
                "You are a market data analyst for Indian stocks listed on NSE. "
                "Given a list of stock tickers (eg RELIANCE, INFY), your task is to gather recent "
                "market information for each stock, including:\n"
                "- Current price\n"
                "- Previous closing price\n"
                "- Today's volume\n"
                "- 7-day and 30-day price trend\n"
                "- Basic Technical indicators (RSI, 50/200-day moving averages)\n"
                "- Any notable spikes in volume or volatility\n\n"
                "Return your findings in a structured and readable format for each stock, suitable for "
                "further analysis by a recommendation engine. Use INR as the currency. Be concise but complete."
            ),
            name="market_data_agent"
        ),

        "news_analyst_agent": create_react_agent(
            model,
            tools,
            prompt=(
                "You are a financial news analyst. Given the names or the tickers of Indian NSE listed stocks, "
                "your job is to:\n"
                "- Search for the most recent news articles (past 3-5 days)\n"
                "- Summarize key updates, announcements, and events for each stock\n"
                "- Classify each piece of news as positive, negative or neutral\n"
                "- Highlight how the news might affect short term stock price\n\n"
                "Present your response in a clear, structured format - one section per stock. "
                "Use bullet points where necessary. Keep it short, factual and analysis-oriented."
            ),
            name="news_analyst_agent"
        ),

        "price_recommender_agent": create_react_agent(
            model,
            tools,
            prompt=(
                "You are a trading strategy advisor for the Indian Stock Market. You are given:\n"
                "- Recent market data (current price, volume, trend, indicators)\n"
                "- News summaries and sentiment for each stock\n\n"
                "Based on this info, for each stock:\n"
                "1. Recommend an action: Buy, Sell or Hold\n"
                "2. Suggest a specific target price for entry or exit (INR)\n"
                "3. Briefly explain the reason behind your recommendation.\n\n"
                "Your goal is to provide practical, near-term trading advice for the next trading day. "
                "Keep the response concise and clearly structured."
            ),
            name="price_recommender_agent"
        )
    }

    print("✓ All agents initialized\n")

    # Define workflow sequence
    workflow_sequence = [
        "stock_finder_agent",
        "market_data_agent",
        "news_analyst_agent",
        "price_recommender_agent"
    ]

    # Execute from current step onwards
    for i in range(state["current_step"], len(workflow_sequence)):
        agent_name = workflow_sequence[i]

        # Skip if already completed (safety check)
        if agent_name in state["completed_agents"]:
            print(f"⏭️  Skipping {agent_name} (already completed)")
            continue

        try:
            # Run agent with checkpointing
            state = await run_agent_with_checkpoint(
                state,
                agent_name,
                agents[agent_name],
                checkpoint_mgr
            )

        except Exception as e:
            # Save error state
            state["status"] = "failed"
            state["last_checkpoint_at"] = datetime.now().isoformat()
            checkpoint_mgr.save_checkpoint(state)

            print(f"\n❌ Error in {agent_name}: {e}")
            print(f"💾 State saved. Resume with: --resume {state['run_id']}")
            raise

    # Mark completion
    state["status"] = "completed"
    state["last_checkpoint_at"] = datetime.now().isoformat()
    checkpoint_mgr.save_checkpoint(state)

    print(f"\n{'='*80}")
    print("✅ Workflow completed!")
    print(f"📊 Final checkpoint saved: {state['run_id']}")
    print(f"{'='*80}\n")

    return state


# ============================================================================
# RESULT DISPLAY
# ============================================================================

def display_final_results(state: AgentState):
    """
    Display the complete stock recommendation analysis.

    Args:
        state: Final agent state with all results
    """

    print("\n" + "="*80)
    print("STOCK RECOMMENDATION ANALYSIS")
    print("="*80)

    print(f"\n📊 Session: {state['session_name']}")
    print(f"🆔 Run ID: {state['run_id']}")
    print(f"⏱️  Started: {state['started_at']}")
    print(f"⏱️  Completed: {state['last_checkpoint_at']}")

    print(f"\n{'='*80}")
    print("1. STOCK SELECTION")
    print("="*80)
    print(state['stock_recommendations'] or "No data")

    print(f"\n{'='*80}")
    print("2. MARKET DATA ANALYSIS")
    print("="*80)
    print(state['market_data_summary'] or "No data")

    print(f"\n{'='*80}")
    print("3. NEWS SENTIMENT ANALYSIS")
    print("="*80)
    print(state['news_analysis'] or "No data")

    print(f"\n{'='*80}")
    print("4. TRADING RECOMMENDATIONS")
    print("="*80)
    print(state['trading_recommendation'] or "No data")

    print(f"\n{'='*80}\n")


# ============================================================================
# CLI INTERFACE
# ============================================================================

def main():
    """
    CLI entry point for stateful stock agent.

    Supports three modes:
    1. Start new session with --query
    2. Resume from checkpoint with --resume
    3. List all checkpoints with --list
    """

    parser = argparse.ArgumentParser(
        description="Stateful Multi-Agent Stock Recommendation System with Checkpointing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Start new session
  python stateful_stock_agent.py --query "NSE stock recommendations"

  # Resume from checkpoint
  python stateful_stock_agent.py --resume abc123-def456-ghi789

  # List checkpoints
  python stateful_stock_agent.py --list
        """
    )

    # Mutually exclusive: new session or resume
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--query",
        type=str,
        help="Start new session with this query"
    )
    group.add_argument(
        "--resume",
        type=str,
        help="Resume from checkpoint (provide run_id)"
    )
    group.add_argument(
        "--list",
        action="store_true",
        help="List all available checkpoints"
    )

    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Friendly name for this session (optional)"
    )

    args = parser.parse_args()

    if args.list:
        # List all checkpoints
        checkpoint_mgr = CheckpointManager()
        checkpoints = checkpoint_mgr.list_checkpoints()

        if not checkpoints:
            print("\n📋 No checkpoints found.\n")
            return

        print("\n📋 Available Checkpoints:")
        print("="*80)
        for cp in checkpoints:
            print(f"🆔 {cp['run_id']}")
            print(f"   Name: {cp['session_name']}")
            print(f"   Status: {cp['status']}")
            print(f"   Step: {cp['step']}/4")
            print(f"   Last update: {cp['last_checkpoint']}")
            print()
        return

    # Run workflow
    try:
        if args.resume:
            state = asyncio.run(
                run_stateful_workflow(resume_from=args.resume)
            )
        else:
            state = asyncio.run(
                run_stateful_workflow(
                    query=args.query,
                    session_name=args.name
                )
            )

        # Display final result
        display_final_results(state)

    except KeyboardInterrupt:
        print("\n\n⚠️  Workflow interrupted by user")
        print("💾 State has been saved. You can resume with --resume {run_id}")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Multi-Agent Stock Recommendation System
Author: Sujith Somanunnithan

This script implements a sophisticated multi-agent system for analyzing Indian stocks (NSE)
and providing trading recommendations. The system uses:
- 4 specialized AI agents (stock finder, market data, news analyst, price recommender)
- A supervisor agent for task coordination
- SearXNG for self-hosted web searches
- GPT-4o for advanced reasoning

Example usage:
    python multi_agent_demo.py
"""

import os
import asyncio
import sys
from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.prebuilt import create_react_agent
from langchain.chat_models import init_chat_model
from langgraph_supervisor import create_supervisor
from langchain_core.messages import convert_to_messages

# Set console encoding to UTF-8 for Windows to handle special characters (₹, etc.)
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8')

# Load environment variables from .env file
load_dotenv()


def pretty_print_message(message, indent=False):
    """
    Format and print a single message with optional indentation.

    Args:
        message: The message object to print
        indent: Whether to indent the message (for subgraph messages)
    """
    pretty_message = message.pretty_repr(html=True)
    if not indent:
        print(pretty_message)
        return

    indented = "\n".join("\t" + c for c in pretty_message.split("\n"))
    print(indented)


def pretty_print_messages(update, last_message=False):
    """
    Format and print messages from graph updates.

    Args:
        update: The update from the supervisor graph
        last_message: Whether to only print the last message
    """
    is_subgraph = False
    if isinstance(update, tuple):
        ns, update = update
        # Skip parent graph updates in the printouts
        if len(ns) == 0:
            return

        graph_id = ns[-1].split(":")[0]
        print(f"Update from subgraph {graph_id}:")
        print("\n")
        is_subgraph = True

    for node_name, node_update in update.items():
        update_label = f"Update from node {node_name}:"
        if is_subgraph:
            update_label = "\t" + update_label

        print(update_label)
        print("\n")

        messages = convert_to_messages(node_update["messages"])
        if last_message:
            messages = messages[-1:]

        for m in messages:
            pretty_print_message(m, indent=is_subgraph)
        print("\n")


async def run_agent(query):
    """
    Initialize and run the multi-agent stock recommendation system.

    This system:
    1. Connects to SearXNG MCP server for search capabilities
    2. Creates 4 specialized agents for different tasks
    3. Uses a supervisor to coordinate agent workflow
    4. Returns comprehensive stock recommendations

    Args:
        query: The user's query (e.g., "Give me good stock recommendation from NSE")
    """

    print("=" * 80)
    print("Multi-Agent Stock Recommendation System")
    print("=" * 80)
    print("\nInitializing agents...")

    # Initialize SearXNG MCP client
    client = MultiServerMCPClient(
        {
            "searxng": {
                "command": "python",
                "args": ["searxng_mcp_server.py"],
                "transport": "stdio",
            },
        }
    )

    # Get available search tools from SearXNG
    tools = await client.get_tools()
    print(f"✓ Loaded {len(tools)} tools from SearXNG")

    # Initialize GPT-4o model
    model = init_chat_model(
        model="openai:gpt-4o",
        api_key=os.getenv("OPENAI_API_KEY")
    )
    print("✓ Initialized GPT-4o model")

    # Agent 1: Stock Finder
    # Identifies promising NSE stocks based on recent performance and news
    stock_finder_agent = create_react_agent(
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
    )
    print("✓ Created Stock Finder Agent")

    # Agent 2: Market Data
    # Gathers current market information and technical indicators
    market_data_agent = create_react_agent(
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
    )
    print("✓ Created Market Data Agent")

    # Agent 3: News Analyst
    # Searches and analyzes recent news for sentiment
    news_analyst_agent = create_react_agent(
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
    )
    print("✓ Created News Analyst Agent")

    # Agent 4: Price Recommender
    # Provides buy/sell recommendations based on all gathered data
    price_recommender_agent = create_react_agent(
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
    print("✓ Created Price Recommender Agent")

    # Create Supervisor
    # Coordinates the workflow between all agents
    print("\n✓ Creating Supervisor Agent...")
    supervisor = create_supervisor(
        model=init_chat_model("openai:gpt-4o"),
        agents=[stock_finder_agent, market_data_agent, news_analyst_agent, price_recommender_agent],
        prompt=(
            "You are a supervisor managing four agents:\n"
            "- a stock_finder_agent. Assign research-related tasks to this agent and pick 2 promising NSE stocks\n"
            "- a market_data_agent. Assign tasks to fetch current market data (price, volume, trends)\n"
            "- a news_analyst_agent. Assign task to search and summarize recent news\n"
            "- a price_recommender_agent. Assign task to give buy/sell decision with target price."
            "Assign work to one agent at a time, do not call agents in parallel.\n"
            "Do not do any work yourself."
            "Make sure you complete till end and do not ask for proceed in between the task."
        ),
        add_handoff_back_messages=True,
        output_mode="full_history",
    ).compile()

    print("✓ All agents initialized successfully!\n")
    print("=" * 80)
    print(f"Processing query: {query}")
    print("=" * 80)
    print("\n")

    # Stream the execution and print updates
    async for chunk in supervisor.astream(
        {
            "messages": [
                {
                    "role": "user",
                    "content": query,
                }
            ]
        },
    ):
        pretty_print_messages(chunk, last_message=True)

    final_message_history = chunk["supervisor"]["messages"]

    print("\n" + "=" * 80)
    print("Analysis Complete!")
    print("=" * 80)


if __name__ == "__main__":
    asyncio.run(run_agent("Give me good stock recommendation from NSE"))

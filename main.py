#!/usr/bin/env python3
"""
Simple Web Search Agent Demo
Author: Sujith Somanunnithan

This script demonstrates a basic AI agent that uses SearXNG for web searches.
The agent can answer questions by searching the web and synthesizing information.

Example usage:
    python main.py
"""

import os
import asyncio
from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.prebuilt import create_react_agent
from langchain.chat_models import init_chat_model

# Load environment variables from .env file
load_dotenv()


async def run_agent():
    """
    Initialize and run a simple web search agent.

    This agent:
    1. Connects to SearXNG MCP server for search capabilities
    2. Uses GPT-4o for reasoning and query generation
    3. Searches the web to answer user questions
    """

    # Initialize SearXNG MCP client
    print("Connecting to SearXNG MCP server...")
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
    print(f"Loaded {len(tools)} tools from SearXNG")

    # Initialize GPT-4o model
    model = init_chat_model(
        model="openai:gpt-4o",
        api_key=os.getenv("OPENAI_API_KEY")
    )

    # Create ReAct agent with search capabilities
    agent = create_react_agent(
        model,
        tools,
        prompt="You are a web search agent with access to SearXNG search tools to get latest data from the web"
    )

    # Run the agent with a sample query
    query = "Tell me available flights from Bangalore to Delhi on Dec 1 2025"
    print(f"\nQuery: {query}\n")
    print("Searching...")

    agent_response = await agent.ainvoke({"messages": query})

    # Print the final response
    print("\nAgent Response:")
    print("-" * 80)
    print(agent_response["messages"][-1].content)
    print("-" * 80)


if __name__ == "__main__":
    asyncio.run(run_agent())

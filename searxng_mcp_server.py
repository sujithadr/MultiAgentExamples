#!/usr/bin/env python3
"""
SearXNG MCP Server
Author: Sujith Somanunnithan

This module creates a Model Context Protocol (MCP) server that exposes SearXNG
search capabilities as standardized tools for LangChain agents.

The server provides three main tools:
- search_web: General web search
- search_news: News-specific search
- search_images: Image search

It acts as a bridge between the MCP protocol and SearXNG's REST API,
translating tool calls into HTTP requests and formatting responses.
"""

import os
import asyncio
import httpx
from typing import Any
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent
from dotenv import load_dotenv

load_dotenv()

# Configuration
SEARXNG_URL = os.getenv("SEARXNG_URL", "http://localhost:8081")
SEARXNG_LANGUAGE = os.getenv("SEARXNG_LANGUAGE", "en")
SEARXNG_TIMEOUT = int(os.getenv("SEARXNG_TIMEOUT", "10"))

# Create MCP server instance
server = Server("searxng")


async def search_searxng(
    query: str,
    categories: str = "general",
    language: str = "en",
    limit: int = 10
) -> dict[str, Any]:
    """
    Make a search request to SearXNG instance.

    Args:
        query: Search query string
        categories: Search category (general, news, images, etc.)
        language: Language code (e.g., 'en', 'hi')
        limit: Maximum number of results to return

    Returns:
        Dictionary containing search results
    """
    params = {
        "q": query,
        "format": "json",
        "categories": categories,
        "language": language,
    }

    async with httpx.AsyncClient(timeout=SEARXNG_TIMEOUT) as client:
        try:
            response = await client.get(f"{SEARXNG_URL}/search", params=params)
            response.raise_for_status()
            data = response.json()

            # Extract and format results
            results = data.get("results", [])[:limit]
            formatted_results = []

            for result in results:
                formatted_results.append({
                    "title": result.get("title", ""),
                    "url": result.get("url", ""),
                    "content": result.get("content", ""),
                    "engine": result.get("engine", ""),
                    "score": result.get("score", 0),
                })

            return {
                "query": query,
                "number_of_results": len(formatted_results),
                "results": formatted_results,
                "suggestions": data.get("suggestions", []),
            }
        except httpx.HTTPError as e:
            return {
                "error": f"HTTP error occurred: {str(e)}",
                "query": query,
                "results": [],
            }
        except Exception as e:
            return {
                "error": f"Error occurred: {str(e)}",
                "query": query,
                "results": [],
            }


@server.list_tools()
async def list_tools() -> list[Tool]:
    """List available SearXNG tools."""
    return [
        Tool(
            name="search_web",
            description=(
                "Search the web using SearXNG. Use this for general web searches, "
                "finding information, looking up facts, or discovering content. "
                "Returns a list of relevant web pages with titles, URLs, and snippets."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query to execute",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of results to return (default: 10)",
                        "default": 10,
                    },
                },
                "required": ["query"],
            },
        ),
        Tool(
            name="search_news",
            description=(
                "Search for news articles using SearXNG. Use this specifically for "
                "finding recent news, articles, press releases, or current events. "
                "Returns news articles with titles, URLs, and summaries."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The news search query to execute",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of news articles to return (default: 10)",
                        "default": 10,
                    },
                },
                "required": ["query"],
            },
        ),
        Tool(
            name="search_images",
            description=(
                "Search for images using SearXNG. Use this to find images, photos, "
                "diagrams, or visual content related to a query."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The image search query to execute",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of images to return (default: 10)",
                        "default": 10,
                    },
                },
                "required": ["query"],
            },
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: Any) -> list[TextContent]:
    """Handle tool execution requests."""

    if name == "search_web":
        query = arguments.get("query", "")
        limit = arguments.get("limit", 10)

        result = await search_searxng(
            query=query,
            categories="general",
            language=SEARXNG_LANGUAGE,
            limit=limit,
        )

        # Format results as readable text
        if "error" in result:
            return [TextContent(type="text", text=f"Error: {result['error']}")]

        output = f"Search results for '{query}':\n\n"
        output += f"Found {result['number_of_results']} results:\n\n"

        for i, res in enumerate(result['results'], 1):
            output += f"{i}. {res['title']}\n"
            output += f"   URL: {res['url']}\n"
            output += f"   {res['content']}\n\n"

        if result.get('suggestions'):
            output += f"\nSuggestions: {', '.join(result['suggestions'])}\n"

        return [TextContent(type="text", text=output)]

    elif name == "search_news":
        query = arguments.get("query", "")
        limit = arguments.get("limit", 10)

        result = await search_searxng(
            query=query,
            categories="news",
            language=SEARXNG_LANGUAGE,
            limit=limit,
        )

        if "error" in result:
            return [TextContent(type="text", text=f"Error: {result['error']}")]

        output = f"News search results for '{query}':\n\n"
        output += f"Found {result['number_of_results']} news articles:\n\n"

        for i, res in enumerate(result['results'], 1):
            output += f"{i}. {res['title']}\n"
            output += f"   URL: {res['url']}\n"
            output += f"   {res['content']}\n\n"

        return [TextContent(type="text", text=output)]

    elif name == "search_images":
        query = arguments.get("query", "")
        limit = arguments.get("limit", 10)

        result = await search_searxng(
            query=query,
            categories="images",
            language=SEARXNG_LANGUAGE,
            limit=limit,
        )

        if "error" in result:
            return [TextContent(type="text", text=f"Error: {result['error']}")]

        output = f"Image search results for '{query}':\n\n"
        output += f"Found {result['number_of_results']} images:\n\n"

        for i, res in enumerate(result['results'], 1):
            output += f"{i}. {res['title']}\n"
            output += f"   URL: {res['url']}\n\n"

        return [TextContent(type="text", text=output)]

    else:
        return [TextContent(
            type="text",
            text=f"Unknown tool: {name}"
        )]


async def main():
    """Run the SearXNG MCP server."""
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options()
        )


if __name__ == "__main__":
    asyncio.run(main())

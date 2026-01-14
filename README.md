# Multi-Agent Stock Recommendation System using LangGraph

An intelligent multi-agent system for Indian stock market (NSE) analysis and recommendations, powered by LangChain, LangGraph, and self-hosted SearXNG search.

**Author:** Sujith Somanunnithan

## Overview

This project implements a sophisticated multi-agent architecture that analyzes Indian stocks (NSE) using AI agents coordinated by a supervisor. Each agent specializes in a specific task - finding stocks, gathering market data, analyzing news, and providing trading recommendations. The system uses SearXNG (a self-hosted metasearch engine) for web searches, ensuring privacy and eliminating external API dependencies.

## Features

- 🤖 **Multi-Agent Architecture**: Four specialized AI agents working collaboratively
  - Stock Finder Agent: Identifies promising NSE-listed stocks
  - Market Data Agent: Gathers price, volume, and technical indicators
  - News Analyst Agent: Searches and analyzes recent financial news
  - Price Recommender Agent: Provides buy/sell/hold recommendations with target prices

- 🔍 **Self-Hosted Search**: Uses SearXNG for privacy-preserving web searches
- 🌐 **MCP Integration**: Model Context Protocol for standardized tool communication
- 🎯 **Supervisor Coordination**: Intelligent task delegation and workflow management
- 📊 **Real-Time Analysis**: Live market data and news sentiment analysis
- 💡 **GPT-4o Powered**: Advanced reasoning using OpenAI's GPT-4o model

## Architecture

```
┌─────────────────────────────────────┐
│   LangGraph Supervisor Agent       │
│   (Orchestrates task delegation)   │
└────────────┬────────────────────────┘
             │
             ├─→ Stock Finder Agent
             │   └─→ Identifies promising stocks
             │
             ├─→ Market Data Agent
             │   └─→ Gathers price & indicators
             │
             ├─→ News Analyst Agent
             │   └─→ Searches & analyzes news
             │
             └─→ Price Recommender Agent
                 └─→ Provides recommendations

            ↕ All agents use ↕

┌─────────────────────────────────────┐
│    SearXNG MCP Server               │
│    (Custom wrapper)                 │
└────────────┬────────────────────────┘
             │
             └─→ SearXNG (localhost:8081)
                 └─→ Self-hosted search engine
```

## Prerequisites

- Python 3.11+
- Docker Desktop (for SearXNG)
- OpenAI API key
- Git

## Installation

### 1. Clone the Repository

```bash
git clone <repository-url>
cd 1.MCP
```

### 2. Set Up SearXNG with Docker

```bash
# Pull and run SearXNG container
docker run -d \
  --name searxng \
  -p 8081:8080 \
  -v "${PWD}/searxng:/etc/searxng" \
  -e BASE_URL=http://localhost:8081/ \
  searxng/searxng
```

Verify SearXNG is running by visiting: http://localhost:8081

### 3. Create Virtual Environment

```bash
python -m venv .venv
```

**Windows:**
```bash
.venv\Scripts\activate
```

**macOS/Linux:**
```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
python -m ensurepip --upgrade
pip install -r requirements.txt
```

### 5. Configure Environment Variables

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_api_key_here
SEARXNG_URL=http://localhost:8081
SEARXNG_LANGUAGE=en
SEARXNG_TIMEOUT=10
```

**Important:** Never commit your `.env` file to version control!

## Project Structure

```
1.MCP/
├── .env                        # Environment variables (not in git)
├── .env.example                # Environment template
├── .gitignore                  # Git ignore rules
├── LICENSE                     # MIT License
├── README.md                   # This file
├── requirements.txt            # Python dependencies
├── searxng_mcp_server.py      # Custom MCP server for SearXNG
├── main.py                     # Simple single-agent demo
├── multi_agent_demo.py         # Advanced multi-agent system
├── stateful_stock_agent.py     # Production-ready with checkpointing
└── checkpoints/                # Saved workflow states (auto-created)
```

## Usage

### Simple Agent (Flight Search Example)

Run the basic agent that searches for flight information:

```bash
python main.py
```

This demonstrates a single AI agent using SearXNG to search the web.

### Multi-Agent Stock Recommendation System

Run the advanced multi-agent system for NSE stock analysis:

```bash
python multi_agent_demo.py
```

**What happens:**

1. **Stock Finder Agent** identifies 2 promising NSE stocks based on recent performance and news
2. **Market Data Agent** gathers current prices, volumes, and technical indicators
3. **News Analyst Agent** searches for recent news and analyzes sentiment
4. **Price Recommender Agent** provides buy/sell recommendations with target prices

**Example Output:**

```
Stocks and Recommendations:

1. Reliance Industries Limited (RELIANCE)
   - Current Price: ₹1,460.60
   - Recommendation: Buy
   - Entry Target Price: ₹1,460
   - Reasoning: Strong technical setup with bullish trend...

2. Infosys Limited (INFY)
   - Current Price: ₹1,580
   - Recommendation: Hold
   - Reasoning: Stable performance with moderate growth potential...
```

### Stateful Agent with Checkpointing (Production-Ready)

The `stateful_stock_agent.py` is a production-ready implementation with full state persistence, checkpointing, and error recovery capabilities. Unlike the basic multi-agent demo, this version can pause, resume, and recover from failures automatically.

#### Quick Start

```bash
# Start new session
python stateful_stock_agent.py --query "Give me good stock recommendation from NSE"

# With custom session name
python stateful_stock_agent.py --query "Find top tech stocks in NSE" --name "tech-stocks-jan-2025"

# List all saved checkpoints
python stateful_stock_agent.py --list

# Resume from a checkpoint
python stateful_stock_agent.py --resume {run_id}
```

#### Example Output

```
🆕 New session: tech-stocks-jan-2025
🆔 Run ID: 998e2545-72e1-42c8-8902-dca4889443eb

================================================================================
Running: stock_finder_agent
================================================================================
✓ stock_finder_agent completed (Step 1/4)

================================================================================
Running: market_data_agent
================================================================================
✓ market_data_agent completed (Step 2/4)

================================================================================
Running: news_analyst_agent
================================================================================
✓ news_analyst_agent completed (Step 3/4)

================================================================================
Running: price_recommender_agent
================================================================================
✓ price_recommender_agent completed (Step 4/4)

✅ Workflow completed!
📊 Final checkpoint saved

================================================================================
STOCK RECOMMENDATION ANALYSIS
================================================================================

1. STOCK SELECTION
   - Persistent Systems Ltd. (PERSISTENT)
   - Oracle Financial Services Software Ltd. (OFSS)

2. MARKET DATA ANALYSIS
   [Price, volume, technical indicators...]

3. NEWS SENTIMENT ANALYSIS
   [Recent news and sentiment analysis...]

4. TRADING RECOMMENDATIONS
   Action: Buy
   Target Price: ₹3,900
   Reasoning: [Detailed analysis...]
```

#### Key Features

- ✅ **Automatic Checkpointing**: State saved after each agent completes
- ✅ **Resumable Workflows**: Continue from any interruption point (network failure, Ctrl+C, errors)
- ✅ **Error Recovery**: Automatically handles failures and allows continuation
- ✅ **Session Management**: Named sessions with unique IDs for tracking
- ✅ **Progress Tracking**: See which agents have completed at any time
- ✅ **State Persistence**: All results saved to disk (JSON checkpoints in `./checkpoints/`)
- ✅ **LangChain Object Preservation**: Messages maintain full structure between agents

#### Technical Architecture

**State Schema:**
```python
class AgentState(TypedDict):
    run_id: str                      # Unique UUID for this execution
    session_name: str                # User-friendly name
    query: str                       # Original query
    current_step: int                # Progress (0-4)
    completed_agents: list[str]      # Completed agent names
    stock_recommendations: str       # Stock Finder result
    market_data_summary: str         # Market Data result
    news_analysis: str               # News Analyst result
    trading_recommendation: str      # Price Recommender result
    messages: list                   # Full LangChain message history
    status: str                      # "running", "completed", "failed"
```

**Checkpoint Flow:**
1. Agent executes with full message context
2. Result extracted and stored in state
3. State serialized to JSON (messages converted for storage)
4. Checkpoint saved to `./checkpoints/{run_id}.json`
5. On resume: Messages converted back to LangChain objects

#### Recovery Scenarios

**Scenario 1: Network timeout during market data**
```bash
✓ Stock Finder completed
✓ Checkpoint saved
⚠️  Market Data Agent - Network timeout
💾 State saved at step 1

# Later, resume exactly where it failed:
python stateful_stock_agent.py --resume abc123-def456
# Continues from Market Data Agent
```

**Scenario 2: User interrupts with Ctrl+C**
```bash
✓ Stock Finder completed
✓ Market Data completed
^C User interrupted
💾 State saved at step 2

# Resume anytime:
python stateful_stock_agent.py --resume abc123-def456
# Jumps straight to News Analyst (skips completed agents)
```

**Scenario 3: View all sessions**
```bash
python stateful_stock_agent.py --list

📋 Available Checkpoints:
🆔 998e2545-72e1-42c8-8902-dca4889443eb
   Name: it-stocks-test
   Status: completed
   Step: 4/4
   Last update: 2026-01-14T18:53:52

🆔 caa2a98f-e1aa-4854-8317-1a83c36d7373
   Name: fix-test-1
   Status: completed
   Step: 4/4
   Last update: 2026-01-14T18:48:53
```

#### Differences from multi_agent_demo.py

| Feature | multi_agent_demo.py | stateful_stock_agent.py |
|---------|---------------------|-------------------------|
| State Management | Implicit (messages only) | Explicit (typed schema) |
| Persistence | None (in-memory) | JSON checkpoints |
| Resumable | No | Yes (from any step) |
| Error Recovery | Fail and restart | Resume from checkpoint |
| CLI Interface | Fixed query in code | Flexible CLI args |
| Session Management | None | UUID + friendly names |
| Message Handling | Supervisor manages internally | Explicit LangChain object preservation |
| Use Case | Quick demos | Production deployments |

#### Why Use Stateful Agent?

**Use stateful_stock_agent.py when:**
- Running long-running analysis that might be interrupted
- Need to track historical sessions
- Want to recover from network/API failures gracefully
- Building production systems with reliability requirements
- Need to audit agent decisions step-by-step

**Use multi_agent_demo.py when:**
- Quick one-off stock analysis
- Testing the system
- Don't need persistence
- Prefer simpler supervisor-based architecture

#### Best Practices

**Session Naming:**
Use descriptive session names to track different analysis types:
```bash
python stateful_stock_agent.py --query "..." --name "pharma-jan-14"
python stateful_stock_agent.py --query "..." --name "tech-swing-trading"
python stateful_stock_agent.py --query "..." --name "banking-sector-analysis"
```

**Checkpoint Management:**
- Regularly review and clean old checkpoints: `python stateful_stock_agent.py --list`
- Keep successful analyses for historical reference
- Delete failed checkpoints after fixing issues
- Checkpoints are stored in `./checkpoints/` (excluded from git)

**Error Handling:**
- Always check the last checkpoint status before resuming
- If an agent consistently fails, check SearXNG connectivity
- Review the checkpoint JSON file for debugging: `cat ./checkpoints/{run_id}.json`

**Performance Tips:**
- Each agent execution takes 5-15 seconds depending on search complexity
- Full workflow (4 agents) typically completes in 30-60 seconds
- Network latency to SearXNG affects performance
- Use `--list` to monitor session progress without running agents

## How It Works

### SearXNG MCP Server

The `searxng_mcp_server.py` acts as a bridge between LangChain agents and your SearXNG instance:

1. **Exposes MCP Tools**: Provides `search_web`, `search_news`, and `search_images` tools
2. **API Translation**: Converts MCP tool calls to SearXNG REST API requests
3. **Result Formatting**: Returns structured search results to agents

### Agent Communication Flow

```
User Query
    ↓
Supervisor Agent (decides which agent to call)
    ↓
Stock Finder Agent → searches for stocks → returns picks
    ↓
Market Data Agent → searches market data → returns metrics
    ↓
News Analyst Agent → searches news → returns sentiment
    ↓
Price Recommender → analyzes all data → returns recommendations
    ↓
Final Response to User
```

## Configuration

### Customizing Search Behavior

Edit `searxng_mcp_server.py`:

```python
# Change default language
SEARXNG_LANGUAGE = "en"  # Change to "hi" for Hindi

# Adjust timeout
SEARXNG_TIMEOUT = 10  # seconds

# Modify result limit
limit: int = 10  # number of results
```

### Customizing Agent Prompts

Edit `multi_agent_demo.py` to modify agent behavior:

```python
stock_finder_agent = create_react_agent(
    model,
    tools,
    prompt="Your custom prompt here..."
)
```

## Troubleshooting

### SearXNG Not Accessible

```bash
# Check if SearXNG is running
docker ps | grep searxng

# Restart SearXNG
docker restart searxng

# View logs
docker logs searxng
```

### Unicode Encoding Errors (Windows)

The code automatically sets UTF-8 encoding for Windows. If issues persist:

```bash
# Set environment variable before running
set PYTHONIOENCODING=utf-8
python multi_agent_demo.py
```

### OpenAI API Errors

- Verify your API key in `.env`
- Check API quota: https://platform.openai.com/usage
- Ensure GPT-4o access is enabled for your account

### Module Not Found Errors

```bash
# Reinstall dependencies
pip install -r requirements.txt --force-reinstall
```

### Stateful Agent Issues

**Old checkpoints failing to resume:**
If you have checkpoints created before January 14, 2026, they may contain incompatible message formats. Delete them and create fresh sessions:

```bash
# Remove old checkpoints
rm ./checkpoints/*.json

# Or delete specific checkpoint
rm ./checkpoints/{run_id}.json

# Start fresh
python stateful_stock_agent.py --query "Your query here"
```

**tool_call_id errors (FIXED):**
The `'tool_call_id'` error that occurred when agents passed messages between each other has been resolved. The fix ensures:
- LangChain message objects maintain full structure during execution
- Messages are only converted to dicts for JSON checkpoint storage
- On resume, dicts are converted back to proper LangChain objects

If you still see this error, ensure you're using the latest version of `stateful_stock_agent.py`.

**Checkpoint directory permissions:**
Ensure the script has write permissions to create the `./checkpoints/` directory:

```bash
# Check permissions
ls -la ./checkpoints

# Fix permissions (Unix/Linux)
chmod 755 ./checkpoints
```

## Dependencies

### Core Packages

- `python-dotenv`: Environment variable management
- `langchain`: LangChain framework
- `langgraph`: Graph-based agent orchestration
- `langchain-mcp-adapters`: MCP to LangChain adapter
- `langchain-openai`: OpenAI integration
- `langgraph_supervisor`: Supervisor agent patterns
- `mcp`: Model Context Protocol SDK

### Automatically Installed

- `httpx`: Async HTTP client for SearXNG API
- `pydantic`: Data validation
- `asyncio`: Async programming support

## Technical Details

### MCP (Model Context Protocol)

MCP is a protocol for standardizing communication between AI models and external tools/data sources. This project uses MCP to:

- Connect LangChain agents to SearXNG
- Standardize tool definitions
- Enable seamless tool discovery and invocation

### LangGraph Supervisor Pattern

The supervisor pattern enables:

- **Centralized Control**: One supervisor manages multiple specialized agents
- **Sequential Execution**: Ensures proper workflow order
- **State Management**: Maintains conversation context across agent handoffs
- **Error Handling**: Graceful failure recovery

### Async Architecture

All MCP operations are asynchronous for:

- Non-blocking I/O
- Better performance with multiple agents
- Scalability for concurrent requests

## Performance Considerations

- **Search Latency**: SearXNG response time depends on configured search engines
- **API Costs**: GPT-4o calls can be expensive; monitor usage
- **Docker Resources**: Ensure Docker has adequate memory (2GB+ recommended)
- **Rate Limiting**: SearXNG has no rate limits, but upstream engines might

## Security & Privacy

- ✅ **Self-Hosted Search**: All queries stay on your machine
- ✅ **No Data Logging**: SearXNG doesn't track searches
- ⚠️ **Protect .env**: Never commit API keys to version control
- ⚠️ **Local Network Only**: SearXNG should not be exposed publicly

## Future Enhancements

- [ ] Add caching layer for repeated queries
- [ ] Implement vector database for historical analysis
- [ ] Support multiple stock exchanges (NASDAQ, NYSE, etc.)
- [ ] Add backtesting capabilities
- [ ] Create web UI dashboard
- [ ] Add email/Telegram notifications

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

MIT License - see LICENSE file for details

## Acknowledgments

- **LangChain Team**: For the excellent agent framework
- **SearXNG Contributors**: For the privacy-focused search engine
- **OpenAI**: For GPT-4o model
- **Anthropic**: For Claude Code development assistance

## Contact

**Author:** Sujith Somanunnithan

For questions, issues, or suggestions, please open an issue on GitHub.

---

**Disclaimer:** This project is for educational and research purposes only. The stock recommendations generated are not financial advice. Always consult with a qualified financial advisor before making investment decisions. The author assumes no liability for any financial losses incurred from using this system.

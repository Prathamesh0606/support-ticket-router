# Support Ticket Router Agent

This project implements a multi-node AI agent using **LangGraph** and **Gemini 2.5 Flash Lite**. The agent automatically categorizes incoming customer support tickets, drafts a tailored response based on the classification, and features a "Human-in-the-Loop" breakpoint for review before finalizing the dispatch.

## Architecture

![Agent Workflow Graph](graph.png)

1. **Agent A (Classifier Node):** Reads the incoming message and leverages Gemini's structured output mechanism to strictly classify the ticket as `Billing`, `Technical`, or `Account`.
2. **Conditional Router:** Examines the state and orchestrates the flow to the appropriate responder node.
3. **Agent B (Responder Nodes):** Three separate nodes generate tailored responses:
    - **Billing**: Acknowledges the issue and requests an Invoice ID.
    - **Technical**: Acknowledges the issue and requests Error Logs.
    - **Account**: Acknowledges the issue and provides a secure password reset link.
4. **Human Review Node:** Pauses the graph execution using LangGraph's `interrupt_before` functionality so a human can approve the drafted response.

## Files
- `data.csv`: A dataset containing 20 detailed, realistic customer support messages across three categories.
- `schemas.py`: Contains the `TypedDict` for the LangGraph State and `Pydantic` schema for structured classification output.
- `agent.py`: Defines the LLM interactions, prompts, node functions, and graph compilation.
- `main.py`: Interactive CLI to demonstrate tracking a ticket through the graph and utilizing the human-in-the-loop feature.
- `evaluate.py`: Evaluation script to measure the classification accuracy of the Classifier node across all 20 tickets.
- `Dockerfile` & `requirements.txt`: Environment configuration for easy packaging.

## Setup Instructions

1. **Install dependencies**:
   Ensure you have Python 3.9+ installed.
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure Environment variables**:
   You need a Google Gemini API key. Create a `.env` file in the root directory:
   ```env
   GOOGLE_API_KEY="your-gemini-api-key-here"
   ```

## Usage

### 1. Run the Interactive Agent (Human-in-the-loop demonstration)
Run `main.py` to see the flow process a ticket and pause for human authorization.
```bash
python main.py
```

### 2. Run the Evaluation Script
Evaluate how well the Gemini 2.5 Flash Lite classifier model categorizes all 20 tickets.
```bash
python evaluate.py
```

### 3. Docker Container (Automated Evaluation)
By default, the Docker container runs the `evaluate.py` script. It generates the metrics CSV. You must mount a volume to your local `output` directory to save these files outside the container.

```bash
# Build the image
docker build -t support-agent .

# Run the container with a volume mount to extract the results
docker run -it --rm \
    --env GOOGLE_API_KEY="your-api-key" \
    -v $(pwd)/output:/app/output \
    support-agent
```

After running, check the `output/` directory on your host machine for `evaluation_results.csv`.

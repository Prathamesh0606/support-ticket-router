import os

import pandas as pd
from dotenv import load_dotenv

# Load environment variables FIRST (Make sure GOOGLE_API_KEY is present)
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))

from agent import build_graph


def run_agent_interactive():
    print("Initializing LangGraph Support Ticket Router...")
    app = build_graph()

    # Let's take the first sample ticket from our CSV
    df = pd.read_csv("data.csv")
    sample_ticket = df.iloc[0]

    print("-" * 50)
    print("New Incoming Customer Ticket:")
    print(f"Ticket ID: {sample_ticket['ticket_id']}")
    print(f"Message: '{sample_ticket['message']}'")
    print("-" * 50)

    initial_state = {
        "ticket_id": str(sample_ticket['ticket_id']),
        "message": sample_ticket['message'],
        "category": "",
        "response": ""
    }

    config = {"configurable": {"thread_id": "interactive_run_01"}}

    print("[Executing LangGraph: Classification -> Drafting Response...]")

    # 1. Run the app until the first breakpoint (human_review)
    for event in app.stream(initial_state, config):
        for key, value in event.items():
            if key == "classifier":
                print(f"[Agent A - Classifier] Category identified: {value['category']}")
            elif key in ["Billing", "Technical", "Account"]:
                print(f"[Agent B - Responder ({key})] Draft response generated.")

    print("[Execution Paused] The graph has reached the Human-in-the-Loop breakpoint.")

    # Fetch the current state at the breakpoint
    state_snapshot = app.get_state(config)
    current_state = state_snapshot.values
    next_node = state_snapshot.next

    print("" + "="*50)
    print("--- HUMAN REVIEW CONSOLE ---")
    print(f"Assigned Category: {current_state.get('category')}")
    print("Proposed Response:")
    print(current_state.get('response'))
    print("="*50 + "")

    print(f"Graph is pending execution at node: {next_node[0]}")
    user_input = input("Approve and send this response? (y/n): ")

    if user_input.lower().strip() == 'y':
        print("[Human Approved] Resuming execution...")
        # 2. Resume execution from the breakpoint by passing `None` as the input
        for event in app.stream(None, config):
            for key, value in event.items():
                if key == "human_review":
                    print("[System] Response has been officially dispatched to the customer.")

        final_state = app.get_state(config).values
        print("--- Final Completed State ---")
        print(f"Ticket ID: {final_state['ticket_id']}")
        print(f"Category: {final_state['category']}")
        print(f"Final Response Dispatched:\n")
        print(final_state['response'])
    else:
        print("[Human Rejected] Execution aborted. Response was discarded.")

if __name__ == "__main__":
    if "GOOGLE_API_KEY" not in os.environ:
        print("ERROR: GOOGLE_API_KEY environment variable is not set. Please add it to a .env file.")
    else:
        run_agent_interactive()

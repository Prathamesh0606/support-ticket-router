import os

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from schemas import TicketClassification, TicketState

# Ensure GOOGLE_API_KEY is available in the environment before running
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0)

# --- Nodes ---

def classify_ticket(state: TicketState) -> dict:
    """Agent A (Classifier): Classifies the ticket."""
    prompt = f"""
    You are a customer support triage agent. Analyze the following customer message
    and classify it into exactly one of these categories:
    - Billing: Payment issues, invoices, refunds, charges, pricing.
    - Technical: Bugs, crashes, latency, APIs, errors, platform features not working.
    - Account: Password resets, email changes, profile settings, 2FA, workspace admins.

    Customer Message:
    "{state['message']}"
    """

    structured_llm = llm.with_structured_output(TicketClassification)
    result = structured_llm.invoke(prompt)

    return {"category": result.category}


def billing_responder(state: TicketState) -> dict:
    """Agent B (Responder - Billing): Asks for Invoice ID."""
    prompt = f"""
    You are a helpful customer support agent handling a Billing issue.
    Draft a direct, professional response acknowledging the user's issue and
    explicitly asking them to provide their Invoice ID or Transaction ID so we can investigate.

    IMPORTANT: Use a simple message format suitable for a support ticket comment (like ServiceNow).
    Do NOT include Subject lines, 'Dear' salutations, or formal 'Sincerely' signatures.
    Just provide the core helpful message.

    Customer Message: "{state['message']}"
    """
    response = llm.invoke(prompt)
    return {"response": response.content}

def technical_responder(state: TicketState) -> dict:
    """Agent B (Responder - Technical): Asks for Error Logs."""
    prompt = f"""
    You are a helpful customer support agent handling a Technical issue.
    Draft a direct, professional response acknowledging the user's issue and
    explicitly asking them to provide their system Error Logs, console output, or exact reproduction steps.

    IMPORTANT: Use a simple message format suitable for a support ticket comment (like ServiceNow).
    Do NOT include Subject lines, 'Dear' salutations, or formal 'Sincerely' signatures.
    Just provide the core helpful message.

    Customer Message: "{state['message']}"
    """
    response = llm.invoke(prompt)
    return {"response": response.content}

def account_responder(state: TicketState) -> dict:
    """Agent B (Responder - Account): Provides password reset link."""
    prompt = f"""
    You are a helpful customer support agent handling an Account issue.
    Draft a direct, professional response acknowledging the user's issue and
    instructing them to use the secure account recovery link: https://example.com/account/recovery
    to reset their password or verify their identity.

    IMPORTANT: Use a simple message format suitable for a support ticket comment (like ServiceNow).
    Do NOT include Subject lines, 'Dear' salutations, or formal 'Sincerely' signatures.
    Just provide the core helpful message.

    Customer Message: "{state['message']}"
    """
    response = llm.invoke(prompt)
    return {"response": response.content}

def human_review_breakpoint(state: TicketState) -> dict:
    """
    A dummy node acting as a breakpoint for Human-in-the-Loop.
    Execution will pause BEFORE this node is executed.
    """
    return {}

# --- Router ---

def route_ticket(state: TicketState) -> str:
    """Conditional router based on the classification category."""
    return state["category"]

# --- Graph Construction ---

def build_graph():
    workflow = StateGraph(TicketState)

    # Add Nodes
    workflow.add_node("classifier", classify_ticket)
    workflow.add_node("Billing", billing_responder)
    workflow.add_node("Technical", technical_responder)
    workflow.add_node("Account", account_responder)
    workflow.add_node("human_review", human_review_breakpoint)

    # Add Edges
    workflow.add_edge(START, "classifier")

    # Conditional Routing from Classifier to Responder
    workflow.add_conditional_edges(
        "classifier",
        route_ticket,
        {
            "Billing": "Billing",
            "Technical": "Technical",
            "Account": "Account"
        }
    )

    # All responders proceed to the Human Review breakpoint
    workflow.add_edge("Billing", "human_review")
    workflow.add_edge("Technical", "human_review")
    workflow.add_edge("Account", "human_review")

    workflow.add_edge("human_review", END)

    memory = MemorySaver()
    app = workflow.compile(
        checkpointer=memory,
        interrupt_before=["human_review"] # Pauses before sending the response
    )
    # app.get_graph().draw_mermaid_png(output_file_path=os.getcwd()+"/graph.png")
    return app

from typing import TypedDict, Literal
from pydantic import BaseModel, Field

class TicketState(TypedDict):
    """
    LangGraph state passing between nodes.
    """
    ticket_id: str
    message: str
    category: str
    response: str

class TicketClassification(BaseModel):
    """
    Structured output schema for the Gemini classification node.
    """
    category: Literal["Billing", "Technical", "Account"] = Field(
        description="The category of the support ticket. Must be one of: 'Billing', 'Technical', 'Account'."
    )
    reasoning: str = Field(
        description="Brief reasoning for why this category was chosen."
    )

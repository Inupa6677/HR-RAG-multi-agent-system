"""
Tools Module
Functions/tools that agents can use via Azure OpenAI function calling

Each tool is:
1. A Python function that does actual work
2. A JSON schema that describes the tool to the LLM
3. Properly validated with Pydantic
"""

from .leave_tools import (
    get_leave_balance_tool,
    get_leave_history_tool,
    LEAVE_TOOLS_SCHEMAS
)

from .policy_tools import (
    search_policy_tool,
    POLICY_TOOLS_SCHEMAS
)

# All available tools
ALL_TOOLS = {
    "get_leave_balance": get_leave_balance_tool,
    "get_leave_history": get_leave_history_tool,
    "search_policy": search_policy_tool,
}

# All tool schemas for Azure OpenAI
ALL_TOOL_SCHEMAS = LEAVE_TOOLS_SCHEMAS + POLICY_TOOLS_SCHEMAS

__all__ = [
    'ALL_TOOLS',
    'ALL_TOOL_SCHEMAS',
    'get_leave_balance_tool',
    'get_leave_history_tool',
    'search_policy_tool',
]

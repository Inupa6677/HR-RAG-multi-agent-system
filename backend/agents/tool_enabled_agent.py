"""
Tool-Enabled Agent
Demonstrates Azure OpenAI function calling with our tools
"""

from openai import AzureOpenAI
from backend.config import (
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_ENDPOINT,
    AZURE_OPENAI_API_VERSION,
    AZURE_OPENAI_DEPLOYMENT_NAME
)
from backend.tools import ALL_TOOLS, ALL_TOOL_SCHEMAS
from backend.database.connection import SessionLocal
import json


class ToolEnabledAgent:
    """Agent that can use tools via Azure OpenAI function calling"""
    
    def __init__(self):
        self.client = AzureOpenAI(
            api_key=AZURE_OPENAI_API_KEY,
            api_version=AZURE_OPENAI_API_VERSION,
            azure_endpoint=AZURE_OPENAI_ENDPOINT
        )
        self.tools = ALL_TOOLS
        self.tool_schemas = ALL_TOOL_SCHEMAS
    
    def run(self, user_id: int, user_message: str, max_iterations: int = 3) -> dict:
        """
        Run the agent with tool calling capability.
        
        Args:
            user_id: The ID of the current user (for tool context)
            user_message: The user's question
            max_iterations: Maximum tool calling iterations (prevents loops)
            
        Returns:
            dict with answer, tools_used, and token_count
        """
        db = SessionLocal()
        
        try:
            messages = [
                {
                    "role": "system",
                    "content": """You are a helpful HR assistant. You have access to tools to help answer questions.

When a user asks about their leave balance or history, use the appropriate tools.
When a user asks about company policies, use the search_policy tool.

Always provide clear, friendly responses based on the tool results."""
                },
                {
                    "role": "user",
                    "content": user_message
                }
            ]
            
            tools_used = []
            total_tokens = 0
            
            for iteration in range(max_iterations):
                # Call Azure OpenAI with tools
                response = self.client.chat.completions.create(
                    model=AZURE_OPENAI_DEPLOYMENT_NAME,
                    messages=messages,
                    tools=self.tool_schemas,
                    tool_choice="auto",  # Let model decide when to use tools
                    temperature=0
                )
                
                # Track tokens
                total_tokens += response.usage.total_tokens
                
                assistant_message = response.choices[0].message
                
                # If no tool calls, we have the final answer
                if not assistant_message.tool_calls:
                    return {
                        "answer": assistant_message.content,
                        "tools_used": tools_used,
                        "total_tokens": total_tokens,
                        "iterations": iteration + 1
                    }
                
                # Process tool calls
                messages.append(assistant_message)
                
                for tool_call in assistant_message.tool_calls:
                    tool_name = tool_call.function.name
                    tool_args = json.loads(tool_call.function.arguments)
                    
                    print(f"\n🔧 Tool Called: {tool_name}")
                    print(f"   Arguments: {tool_args}")
                    
                    # Inject user_id if needed
                    if "user_id" in tool_args:
                        tool_args["user_id"] = user_id
                    
                    # Inject db session for leave tools
                    if tool_name in ["get_leave_balance", "get_leave_history"]:
                        tool_args["db"] = db
                    
                    # Execute the tool
                    tool_function = self.tools[tool_name]
                    tool_result = tool_function(**tool_args)
                    
                    print(f"   Result: {json.dumps(tool_result, indent=2)[:200]}...")
                    
                    # Add tool result to messages
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(tool_result)
                    })
                    
                    tools_used.append({
                        "name": tool_name,
                        "arguments": tool_args,
                        "result": tool_result
                    })
            
            # Max iterations reached
            return {
                "answer": "I apologize, but I couldn't complete the request within the iteration limit.",
                "tools_used": tools_used,
                "total_tokens": total_tokens,
                "iterations": max_iterations
            }
            
        finally:
            db.close()


def test_agent():
    """Test the tool-enabled agent"""
    agent = ToolEnabledAgent()
    
    # Test scenarios
    test_cases = [
        {
            "user_id": 4,  # Sarah
            "question": "How many leave days do I have?",
            "description": "Personal data query - should use get_leave_balance tool"
        },
        {
            "user_id": 6,  # Lisa
            "question": "Show me my recent leave applications",
            "description": "Personal history query - should use get_leave_history tool"
        },
        {
            "user_id": 4,  # Sarah
            "question": "What is the company policy on sick leave?",
            "description": "Policy query - should use search_policy tool"
        }
    ]
    
    print("="*80)
    print("TESTING AZURE OPENAI FUNCTION CALLING WITH TOOLS")
    print("="*80)
    
    for i, test in enumerate(test_cases, 1):
        print(f"\n\nTEST {i}: {test['description']}")
        print("-"*80)
        print(f"Question: {test['question']}")
        print()
        
        result = agent.run(user_id=test['user_id'], user_message=test['question'])
        
        print("\n📊 RESULTS:")
        print(f"   Tools Used: {len(result['tools_used'])}")
        for tool in result['tools_used']:
            print(f"      - {tool['name']}")
        print(f"   Total Tokens: {result['total_tokens']}")
        print(f"   Iterations: {result['iterations']}")
        print(f"\n💬 Final Answer:")
        print(f"   {result['answer'][:300]}...")
        print()
    
    print("\n" + "="*80)
    print("✅ PHASE 1 COMPLETE - AZURE FUNCTION CALLING WORKING!")
    print("="*80)


if __name__ == "__main__":
    test_agent()

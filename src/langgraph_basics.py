"""
LangGraph Basics - Learning the fundamentals
This file demonstrates core LangGraph concepts before building the full RAG workflow.
"""

from typing import TypedDict
from langgraph.graph import StateGraph, END

# 1. STATE: TypedDict defines what data flows through the graph
class SimpleState(TypedDict):
    input: str
    step1_output: str
    step2_output: str
    final_result: str

# 2. NODES: Functions that modify state
def node_step1(state: SimpleState) -> SimpleState:
    """First processing step - converts input to uppercase"""
    print(f"  [Step 1] Input: {state['input']}")
    state['step1_output'] = state['input'].upper()
    print(f"  [Step 1] Output: {state['step1_output']}")
    return state

def node_step2(state: SimpleState) -> SimpleState:
    """Second processing step - adds prefix"""
    print(f"  [Step 2] Input: {state['step1_output']}")
    state['step2_output'] = f"PROCESSED: {state['step1_output']}"
    print(f"  [Step 2] Output: {state['step2_output']}")
    return state

def node_finalize(state: SimpleState) -> SimpleState:
    """Final step - stores result"""
    print(f"  [Finalize] Input: {state['step2_output']}")
    state['final_result'] = state['step2_output']
    print(f"  [Finalize] Final Result: {state['final_result']}")
    return state

# 3. BUILD THE GRAPH
def create_simple_graph():
    """Creates a linear graph: START -> Step1 -> Step2 -> Finalize -> END"""
    
    # Initialize the graph with the state schema
    workflow = StateGraph(SimpleState)
    
    # Add nodes (functions that process state)
    workflow.add_node("step1", node_step1)
    workflow.add_node("step2", node_step2)
    workflow.add_node("finalize", node_finalize)
    
    # Define edges (control flow between nodes)
    workflow.set_entry_point("step1")  # Start here
    workflow.add_edge("step1", "step2")  # step1 -> step2
    workflow.add_edge("step2", "finalize")  # step2 -> finalize
    workflow.add_edge("finalize", END)  # finalize -> END
    
    # Compile the graph
    app = workflow.compile()
    return app

# 4. RUN THE GRAPH
def test_simple_graph():
    """Test the simple graph with a sample input"""
    print("="*60)
    print("Testing Simple LangGraph Workflow")
    print("="*60)
    
    # Create the graph
    app = create_simple_graph()
    
    # Initial state
    initial_state = {
        "input": "hello langgraph",
        "step1_output": "",
        "step2_output": "",
        "final_result": ""
    }
    
    print("\n📥 Initial State:")
    print(f"  Input: {initial_state['input']}")
    
    print("\n⚙️  Executing Graph...")
    
    # Run the graph
    final_state = app.invoke(initial_state)
    
    print("\n📤 Final State:")
    print(f"  Input: {final_state['input']}")
    print(f"  Step 1 Output: {final_state['step1_output']}")
    print(f"  Step 2 Output: {final_state['step2_output']}")
    print(f"  Final Result: {final_state['final_result']}")
    
    print("\n✅ Graph execution completed successfully!")
    print("="*60)

if __name__ == "__main__":
    test_simple_graph()
    
    print("\n\n" + "="*60)
    print("Key Concepts Demonstrated:")
    print("="*60)
    print("1. State (TypedDict): Data structure that flows through graph")
    print("2. Nodes (functions): Process and modify state")
    print("3. Edges: Define the flow between nodes")
    print("4. StateGraph: Container for nodes and edges")
    print("5. END: Special marker for graph termination")
    print("="*60)

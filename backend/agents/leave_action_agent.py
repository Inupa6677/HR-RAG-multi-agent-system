"""
Leave Action Agent - Handles leave application requests with multi-step conversation.

Flow:
1. User: "I need 3 days off next week"
2. Agent: Parses → Validates → Asks confirmation
3. User: "Yes" / "No"
4. Agent: Submits (if yes) or Cancels (if no)

Uses Azure OpenAI function calling for tools:
- parse_leave_request
- check_eligibility  
- submit_leave_application

State Management:
- In-memory dict (Phase 2)
- 5-minute timeout for confirmations
"""

from openai import AzureOpenAI
from datetime import datetime, timedelta
from sqlalchemy.orm import Session
from backend.tools.action_tools import (
    parse_leave_request,
    check_eligibility,
    submit_leave_application,
    ACTION_TOOLS_SCHEMAS
)
from backend.config import (
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_ENDPOINT,
    AZURE_OPENAI_API_VERSION,
)
import json
from typing import Dict, Any, Optional

# Initialize Azure OpenAI client
client = AzureOpenAI(
    api_key=AZURE_OPENAI_API_KEY,
    api_version=AZURE_OPENAI_API_VERSION,
    azure_endpoint=AZURE_OPENAI_ENDPOINT
)

# In-memory conversation state (Phase 2)
# Format: {user_id: {parsed_request, eligibility, timestamp, awaiting_leave_type, dates_info}}
conversation_state: Dict[int, Dict[str, Any]] = {}

CONFIRMATION_TIMEOUT_MINUTES = 5


class LeaveActionAgent:
    """
    Handles leave application requests with multi-step conversation flow.
    """
    
    @staticmethod
    def handle_request(user_id: int, message: str, db: Session) -> str:
        """
        Handle initial leave request or confirmation response.
        
        Args:
            user_id: User's ID
            message: User's message
            db: Database session
            
        Returns:
            Agent's response message
        """
        # Check if user has pending confirmation
        state = conversation_state.get(user_id)
        
        if state:
            # Check if confirmation timeout
            timeout = state.get('timestamp', datetime.now()) + timedelta(minutes=CONFIRMATION_TIMEOUT_MINUTES)
            
            if datetime.now() > timeout:
                # Clear expired state
                conversation_state.pop(user_id, None)
                return "Your previous leave request timed out. Please submit a new request."
            
            # Check if awaiting leave type selection
            if state.get('awaiting_leave_type'):
                return LeaveActionAgent._handle_leave_type_selection(user_id, message, db)
            
            # Handle confirmation
            return LeaveActionAgent._handle_confirmation(user_id, message, db)
        else:
            # New leave request
            return LeaveActionAgent._handle_new_request(user_id, message, db)
    
    @staticmethod
    def _handle_new_request(user_id: int, message: str, db: Session) -> str:
        """
        Parse and validate a new leave request.
        
        Step 1: Parse natural language
        Step 1.5: If leave type not specified, ask user to choose and show balances
        Step 2: Validate eligibility
        Step 3: Ask for confirmation
        """
        try:
            # Step 1: Parse request
            parsed = parse_leave_request(message)
            
            if not parsed['success']:
                return f"I couldn't understand your leave request. {parsed.get('error', 'Please try again with specific dates.')}"
            
            # Step 1.5: Check if leave type was not specified (defaulted to 'annual')
            # We'll detect this by checking if the original message mentions a leave type
            message_lower = message.lower()
            has_leave_type = any(ltype in message_lower for ltype in ['annual', 'sick', 'personal', 'casual', 'vacation'])
            
            if not has_leave_type:
                # Ask user to select leave type and show balances
                return LeaveActionAgent._ask_for_leave_type(user_id, parsed, db)
            
            # Step 2: Check eligibility
            eligibility = check_eligibility(
                user_id=user_id,
                leave_type=parsed['leave_type'],
                start_date=parsed['start_date'],
                end_date=parsed['end_date'],
                working_days=parsed['working_days'],
                db=db
            )
            
            if not eligibility['valid']:
                return f"Sorry, your leave request cannot be approved. Reason: {eligibility['reason']}"
            
            # Step 3: Save state and ask confirmation
            conversation_state[user_id] = {
                'parsed_request': parsed,
                'eligibility': eligibility,
                'timestamp': datetime.now(),
                'awaiting_leave_type': False
            }
            
            # Format confirmation message
            leave_type = parsed['leave_type'].title()
            start = parsed['start_date']
            end = parsed['end_date']
            days = parsed['working_days']
            reason = parsed.get('reason', 'Not specified')
            balance_after = eligibility.get('balance_after', 'N/A')
            
            confirmation_msg = f"""
I've reviewed your leave request:

**Leave Type:** {leave_type}
**Dates:** {start} to {end}
**Working Days:** {days}
**Reason:** {reason}
**Your balance after approval:** {balance_after} days remaining

Would you like me to submit this application? Reply 'yes' to confirm or 'no' to cancel.
            """.strip()
            
            return confirmation_msg
            
        except Exception as e:
            return f"Error processing your request: {str(e)}"
    
    @staticmethod
    def _ask_for_leave_type(user_id: int, parsed: dict, db: Session) -> str:
        """
        Ask user to select leave type and show available balances.
        """
        from backend.database.models import LeaveBalance
        
        # Get current year balances
        current_year = datetime.now().year
        balances = db.query(LeaveBalance).filter(
            LeaveBalance.user_id == user_id,
            LeaveBalance.year == current_year
        ).all()
        
        # Format balance information
        balance_info = []
        for balance in balances:
            leave_type = balance.leave_type.title()
            remaining = balance.remaining_days
            balance_info.append(f"  • **{leave_type}**: {remaining} days available")
        
        balance_text = "\n".join(balance_info) if balance_info else "  No leave balance found"
        
        # Save state with dates info
        conversation_state[user_id] = {
            'dates_info': parsed,
            'awaiting_leave_type': True,
            'timestamp': datetime.now()
        }
        
        # Format message
        start = parsed['start_date']
        end = parsed['end_date']
        days = parsed['working_days']
        
        return f"""
I see you want to apply for leave from **{start} to {end}** ({days} working days).

What type of leave would you like to apply for? Here are your available balances:

{balance_text}

Please reply with the leave type: **annual**, **sick**, or **personal**.
        """.strip()
    
    @staticmethod
    def _handle_leave_type_selection(user_id: int, message: str, db: Session) -> str:
        """
        Handle user's leave type selection.
        """
        state = conversation_state.get(user_id)
        if not state or not state.get('awaiting_leave_type'):
            return "No pending leave type selection. Please submit a new leave request."
        
        # Parse leave type from message
        message_lower = message.lower().strip()
        
        # Map casual/vacation to annual
        leave_type_map = {
            'annual': 'annual',
            'sick': 'sick',
            'personal': 'personal',
            'casual': 'annual',  # Map casual to annual
            'vacation': 'annual'  # Map vacation to annual
        }
        
        selected_type = None
        for key, value in leave_type_map.items():
            if key in message_lower:
                selected_type = value
                break
        
        if not selected_type:
            return "I didn't understand the leave type. Please reply with: **annual**, **sick**, or **personal**."
        
        # Get saved dates info
        dates_info = state['dates_info']
        dates_info['leave_type'] = selected_type
        
        # Now validate eligibility
        eligibility = check_eligibility(
            user_id=user_id,
            leave_type=selected_type,
            start_date=dates_info['start_date'],
            end_date=dates_info['end_date'],
            working_days=dates_info['working_days'],
            db=db
        )
        
        if not eligibility['valid']:
            # Clear state and show error
            conversation_state.pop(user_id, None)
            return f"Sorry, your {selected_type} leave request cannot be approved. Reason: {eligibility['reason']}"
        
        # Update state for confirmation
        conversation_state[user_id] = {
            'parsed_request': dates_info,
            'eligibility': eligibility,
            'timestamp': datetime.now(),
            'awaiting_leave_type': False
        }
        
        # Format confirmation message
        leave_type = selected_type.title()
        start = dates_info['start_date']
        end = dates_info['end_date']
        days = dates_info['working_days']
        reason = dates_info.get('reason', 'Not specified')
        balance_after = eligibility.get('balance_after', 'N/A')
        
        confirmation_msg = f"""
I've reviewed your leave request:

**Leave Type:** {leave_type}
**Dates:** {start} to {end}
**Working Days:** {days}
**Reason:** {reason}
**Your balance after approval:** {balance_after} days remaining

Would you like me to submit this application? Reply 'yes' to confirm or 'no' to cancel.
        """.strip()
        
        return confirmation_msg
    
    @staticmethod
    def _handle_confirmation(user_id: int, message: str, db: Session) -> str:
        """
        Handle user's confirmation (yes/no).
        """
        # Get saved state
        state = conversation_state.get(user_id)
        
        if not state:
            return "No pending leave request found. Please submit a new request."
        
        # Check if user confirmed
        message_lower = message.lower().strip()
        
        # More flexible matching for yes
        if any(word in message_lower for word in ['yes', 'confirm', 'approve', 'submit', 'ok', 'okay', 'sure', 'go ahead', 'proceed']):
            # Submit application
            parsed = state['parsed_request']
            
            result = submit_leave_application(
                user_id=user_id,
                leave_type=parsed['leave_type'],
                start_date=parsed['start_date'],
                end_date=parsed['end_date'],
                working_days=parsed['working_days'],
                reason=parsed.get('reason', 'Personal'),
                db=db
            )
            
            # Clear state
            conversation_state.pop(user_id, None)
            
            if result['success']:
                app_num = result['application_number']
                return f"""
✅ **Leave application confirmed!**

**Application Number:** {app_num}
**Status:** Approved
**Dates:** {result['start_date']} to {result['end_date']}
**Working Days:** {result['working_days']}

Your leave has been confirmed and added to the system.
                """.strip()
            else:
                return f"Failed to submit application: {result.get('error', 'Unknown error')}"
        
        # More flexible matching for no
        elif any(word in message_lower for word in ['no', 'cancel', 'reject', 'abort', 'stop', 'nevermind', 'never mind', 'don\'t']):
            # Cancel request
            conversation_state.pop(user_id, None)
            return "Leave request cancelled. No application was submitted."
        
        else:
            # Unclear response - ask again
            return "Please reply 'yes' to confirm or 'no' to cancel your leave request."
    
    @staticmethod
    def clear_state(user_id: int) -> None:
        """Clear conversation state for a user."""
        conversation_state.pop(user_id, None)
    
    @staticmethod
    def get_state(user_id: int) -> Optional[Dict[str, Any]]:
        """Get current conversation state for a user."""
        return conversation_state.get(user_id)


# Alternative: Using Azure OpenAI function calling (more advanced)
class LeaveActionAgentWithTools:
    """
    Enhanced version using Azure OpenAI's function calling.
    This allows the LLM to decide which tools to use.
    """
    
    @staticmethod
    def handle_with_tools(user_id: int, message: str, db: Session) -> str:
        """
        Use Azure OpenAI function calling to handle leave requests.
        
        The LLM will automatically:
        1. Call parse_leave_request
        2. Call check_eligibility
        3. Format response
        """
        try:
            # Check for pending confirmation first
            state = conversation_state.get(user_id)
            
            if state:
                # Handle confirmation without LLM (save tokens)
                return LeaveActionAgent._handle_confirmation(user_id, message, db)
            
            # System prompt for leave agent
            system_prompt = f"""You are a leave application assistant.
            
Your role:
1. Parse user's leave request using parse_leave_request tool
2. Validate eligibility using check_eligibility tool
3. Present results and ask for confirmation
4. DO NOT call submit_leave_application - save that for user confirmation

User ID: {user_id}
Current date: {datetime.now().date()}

Be concise and professional."""
            
            # Initial LLM call with tools
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": message}
                ],
                tools=ACTION_TOOLS_SCHEMAS[:2],  # Only parse and check_eligibility
                tool_choice="auto",
                temperature=0,
                max_tokens=500
            )
            
            message_obj = response.choices[0].message
            
            # Check if tools were called
            if message_obj.tool_calls:
                # Execute tools
                tool_results = []
                parsed_data = None
                eligibility_data = None
                
                for tool_call in message_obj.tool_calls:
                    tool_name = tool_call.function.name
                    args = json.loads(tool_call.function.arguments)
                    
                    if tool_name == "parse_leave_request":
                        result = parse_leave_request(args['text'])
                        parsed_data = result
                        tool_results.append({
                            "tool_call_id": tool_call.id,
                            "role": "tool",
                            "name": tool_name,
                            "content": json.dumps(result)
                        })
                    
                    elif tool_name == "check_eligibility":
                        # Add user_id from context
                        args['user_id'] = user_id
                        args['db'] = db
                        result = check_eligibility(**args)
                        eligibility_data = result
                        tool_results.append({
                            "tool_call_id": tool_call.id,
                            "role": "tool",
                            "name": tool_name,
                            "content": json.dumps(result)
                        })
                
                # Get final response with tool results
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": message},
                    message_obj
                ] + tool_results
                
                final_response = client.chat.completions.create(
                    model="gpt-4o",
                    messages=messages,
                    temperature=0,
                    max_tokens=300
                )
                
                # Save state if eligible
                if eligibility_data and eligibility_data.get('valid'):
                    conversation_state[user_id] = {
                        'parsed_request': parsed_data,
                        'eligibility': eligibility_data,
                        'timestamp': datetime.now()
                    }
                
                return final_response.choices[0].message.content
            
            else:
                # No tools called - direct response
                return message_obj.content
                
        except Exception as e:
            return f"Error: {str(e)}"

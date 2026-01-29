"""
Leave Action Tools
Tools for submitting and managing leave applications
"""

from openai import AzureOpenAI
from datetime import datetime, timedelta
from sqlalchemy.orm import Session
from sqlalchemy import func
from backend.database.models import LeaveBalance, LeaveApplication, User
from backend.config import (
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_ENDPOINT,
    AZURE_OPENAI_API_VERSION,
)
import json
from typing import Optional


# Initialize Azure OpenAI client
client = AzureOpenAI(
    api_key=AZURE_OPENAI_API_KEY,
    api_version=AZURE_OPENAI_API_VERSION,
    azure_endpoint=AZURE_OPENAI_ENDPOINT
)


def calculate_working_days(start_date: datetime.date, end_date: datetime.date) -> int:
    """
    Calculate number of working days (excluding weekends) between two dates.
    
    Args:
        start_date: Start date (inclusive)
        end_date: End date (inclusive)
        
    Returns:
        Number of working days
    """
    working_days = 0
    current_date = start_date
    
    while current_date <= end_date:
        # Monday = 0, Sunday = 6
        if current_date.weekday() < 5:  # Monday to Friday
            working_days += 1
        current_date += timedelta(days=1)
    
    return working_days


def parse_leave_request(text: str) -> dict:
    """
    Parse natural language leave request using Azure OpenAI.
    
    Uses JSON mode for deterministic output and gpt-4o-mini for cost efficiency.
    
    Args:
        text: Natural language leave request
        Example: "I need 3 days off next week for vacation"
        
    Returns:
        dict with structured leave request data
        {
            "success": True/False,
            "leave_type": "annual/sick/personal",
            "start_date": "YYYY-MM-DD",
            "end_date": "YYYY-MM-DD",
            "working_days": int,
            "reason": str,
            "error": str (if failed)
        }
    """
    today = datetime.now().date()
    
    # System prompt for parsing
    system_prompt = f"""You are a leave request parser. Extract structured information from natural language.

Current date: {today.strftime('%Y-%m-%d')} ({today.strftime('%A')})

Extract:
1. leave_type: "annual", "sick", or "personal" (default to "annual" if not specified)
2. start_date: YYYY-MM-DD format
3. end_date: YYYY-MM-DD format
4. reason: Brief reason for leave

Rules:
- Convert relative dates ("next week", "tomorrow") to exact dates
- If only duration given ("3 days"), assume starting from tomorrow or next working day
- Both dates must be in the future (after {today})
- end_date must be >= start_date
- Return valid dates only

Output must be valid JSON."""

    user_prompt = f"Parse this leave request: {text}"
    
    try:
        # Use JSON mode for structured output
        response = client.chat.completions.create(
            model="gpt-4o",  # Using gpt-4o (gpt-4o-mini not deployed)
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            response_format={"type": "json_object"},
            temperature=0,  # Deterministic
            max_tokens=200  # Short output
        )
        
        # Parse JSON response
        parsed = json.loads(response.choices[0].message.content)
        
        # Validate required fields
        if not all(k in parsed for k in ['leave_type', 'start_date', 'end_date']):
            return {
                "success": False,
                "error": "Could not extract all required information from the request"
            }
        
        # Convert string dates to date objects
        try:
            start_date = datetime.strptime(parsed['start_date'], '%Y-%m-%d').date()
            end_date = datetime.strptime(parsed['end_date'], '%Y-%m-%d').date()
        except ValueError:
            return {
                "success": False,
                "error": "Invalid date format in parsed request"
            }
        
        # Validate dates are in the future
        if start_date <= today:
            return {
                "success": False,
                "error": f"Start date must be in the future. Earliest allowed: {(today + timedelta(days=1)).strftime('%Y-%m-%d')}"
            }
        
        # Validate end_date >= start_date
        if end_date < start_date:
            return {
                "success": False,
                "error": "End date cannot be before start date"
            }
        
        # Calculate working days (excluding weekends)
        working_days = calculate_working_days(start_date, end_date)
        
        if working_days == 0:
            return {
                "success": False,
                "error": "Leave request contains no working days (weekend only)"
            }
        
        # Validate leave type
        valid_types = ['annual', 'sick', 'personal']
        leave_type = parsed['leave_type'].lower()
        if leave_type not in valid_types:
            leave_type = 'annual'  # Default
        
        return {
            "success": True,
            "leave_type": leave_type,
            "start_date": start_date.strftime('%Y-%m-%d'),
            "end_date": end_date.strftime('%Y-%m-%d'),
            "working_days": working_days,
            "reason": parsed.get('reason', 'Not specified')
        }
        
    except Exception as e:
        return {
            "success": False,
            "error": f"Failed to parse leave request: {str(e)}"
        }


def get_pending_conflicts(user_id: int, start_date: str, end_date: str, db: Session) -> dict:
    """
    Check for pending or approved leave applications that overlap with requested dates.
    
    Args:
        user_id: User's ID
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        db: Database session
        
    Returns:
        dict with conflict information
    """
    try:
        start = datetime.strptime(start_date, '%Y-%m-%d').date()
        end = datetime.strptime(end_date, '%Y-%m-%d').date()
        
        # Query for overlapping applications (only approved ones)
        overlapping = db.query(LeaveApplication).filter(
            LeaveApplication.user_id == user_id,
            LeaveApplication.status == 'approved',
            # Overlaps if: (start <= other_end) AND (end >= other_start)
            LeaveApplication.start_date <= end,
            LeaveApplication.end_date >= start
        ).all()
        
        if overlapping:
            conflicts = [
                {
                    "application_number": app.application_number,
                    "start_date": app.start_date.strftime('%Y-%m-%d'),
                    "end_date": app.end_date.strftime('%Y-%m-%d'),
                    "status": app.status
                }
                for app in overlapping
            ]
            
            return {
                "has_conflicts": True,
                "conflicts": conflicts
            }
        
        return {
            "has_conflicts": False,
            "conflicts": []
        }
        
    except Exception as e:
        return {
            "has_conflicts": False,
            "conflicts": [],
            "error": str(e)
        }


def check_eligibility(user_id: int, leave_type: str, start_date: str, 
                     end_date: str, working_days: int, db: Session) -> dict:
    """
    Validate leave request against balance and policy rules.
    
    Checks:
    1. Sufficient leave balance
    2. No overlapping applications
    3. Policy limits (max consecutive days)
    4. Notice period (for annual leave)
    
    Args:
        user_id: User's ID
        leave_type: Type of leave (annual/sick/personal)
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        working_days: Number of working days
        db: Database session
        
    Returns:
        dict with validation result
    """
    try:
        # Get user
        user = db.query(User).filter(User.id == user_id).first()
        if not user:
            return {
                "valid": False,
                "reason": "User not found"
            }
        
        # Check 1: Sufficient balance?
        current_year = datetime.now().year
        balance = db.query(LeaveBalance).filter(
            LeaveBalance.user_id == user_id,
            LeaveBalance.leave_type == leave_type,
            LeaveBalance.year == current_year
        ).first()
        
        if not balance:
            return {
                "valid": False,
                "reason": f"No {leave_type} leave balance found for {current_year}"
            }
        
        available = balance.remaining_days
        if available < working_days:
            return {
                "valid": False,
                "reason": f"Insufficient {leave_type} balance. Need {working_days} days, have {available} days available"
            }
        
        # Check 2: Overlapping applications?
        conflicts = get_pending_conflicts(user_id, start_date, end_date, db)
        if conflicts['has_conflicts']:
            conflict_apps = ', '.join([c['application_number'] for c in conflicts['conflicts']])
            return {
                "valid": False,
                "reason": f"Dates overlap with existing application(s): {conflict_apps}"
            }
        
        # Check 3: Policy rules
        # Rule: Max 10 consecutive working days for annual leave
        if leave_type == 'annual' and working_days > 10:
            return {
                "valid": False,
                "reason": "Annual leave cannot exceed 10 consecutive working days per policy"
            }
        
        # Rule: Min 2 days notice for annual leave (sick leave exempt)
        if leave_type == 'annual':
            start = datetime.strptime(start_date, '%Y-%m-%d').date()
            today = datetime.now().date()
            days_until_start = (start - today).days
            
            if days_until_start < 2:
                return {
                    "valid": False,
                    "reason": "Annual leave requires minimum 2 days advance notice"
                }
        
        # All checks passed
        balance_after = available - working_days
        
        return {
            "valid": True,
            "current_balance": float(available),
            "balance_after": float(balance_after),
            "working_days": working_days
        }
        
    except Exception as e:
        return {
            "valid": False,
            "reason": f"Validation error: {str(e)}"
        }


        return {
            "valid": False,
            "reason": f"Validation error: {str(e)}"
        }


def submit_leave_application(user_id: int, leave_type: str, start_date: str,
                            end_date: str, working_days: int, reason: str, db: Session) -> dict:
    """
    Submit a leave application with database transaction safety.
    
    Creates:
    1. New leave_application record
    2. Updates leave_balances (pending_days)
    3. Generates unique application number
    
    Uses transaction to ensure all-or-nothing commit.
    
    Args:
        user_id: User's ID
        leave_type: Type of leave (annual/sick/personal)
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        working_days: Number of working days
        reason: Reason for leave
        db: Database session
        
    Returns:
        dict with submission result
    """
    try:
        # Convert dates
        start = datetime.strptime(start_date, '%Y-%m-%d').date()
        end = datetime.strptime(end_date, '%Y-%m-%d').date()
        current_year = datetime.now().year
        
        # Generate unique application number (LA-YYYY-NNN)
        # Get max number for current year
        max_app = db.query(func.max(LeaveApplication.application_number)).filter(
            LeaveApplication.application_number.like(f'LA-{current_year}-%')
        ).scalar()
        
        if max_app:
            # Extract number and increment
            last_num = int(max_app.split('-')[2])
            new_num = last_num + 1
        else:
            # First application this year
            new_num = 1
        
        application_number = f"LA-{current_year}-{new_num:03d}"
        
        # START TRANSACTION (automatic with session)
        
        # Create application record (auto-approved for practice)
        application = LeaveApplication(
            application_number=application_number,
            user_id=user_id,
            leave_type=leave_type,
            start_date=start,
            end_date=end,
            total_days=float(working_days),
            reason=reason,
            status="approved",  # Auto-approve for practice project
            applied_at=datetime.now(),
            approved_at=datetime.now(),  # Set approval timestamp
            approved_by=user_id  # Self-approved
        )
        db.add(application)
        
        # Update balance (increment used_days instead of pending_days)
        balance = db.query(LeaveBalance).filter(
            LeaveBalance.user_id == user_id,
            LeaveBalance.leave_type == leave_type,
            LeaveBalance.year == current_year
        ).first()
        
        if not balance:
            raise ValueError(f"Leave balance not found for {leave_type} in {current_year}")
        
        balance.used_days = float(balance.used_days) + float(working_days)
        
        # COMMIT TRANSACTION
        db.commit()
        db.refresh(application)  # Get updated data
        
        return {
            "success": True,
            "application_number": application_number,
            "status": "approved",
            "start_date": start_date,
            "end_date": end_date,
            "working_days": working_days,
            "leave_type": leave_type
        }
        
    except Exception as e:
        # ROLLBACK on error
        db.rollback()
        return {
            "success": False,
            "error": f"Failed to submit application: {str(e)}"
        }


# Tool schemas for Azure OpenAI function calling
ACTION_TOOLS_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "parse_leave_request",
            "description": "Parse a natural language leave request and extract structured information including dates, leave type, and reason. Use this when user wants to apply for leave, request time off, or book leave.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The natural language leave request from the user"
                    }
                },
                "required": ["text"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "check_eligibility",
            "description": "Validate if a leave request is eligible based on balance, policy rules, and conflicts. Use after parsing a leave request to check if it can be approved.",
            "parameters": {
                "type": "object",
                "properties": {
                    "user_id": {
                        "type": "integer",
                        "description": "The ID of the user requesting leave"
                    },
                    "leave_type": {
                        "type": "string",
                        "enum": ["annual", "sick", "personal"],
                        "description": "Type of leave"
                    },
                    "start_date": {
                        "type": "string",
                        "description": "Start date in YYYY-MM-DD format"
                    },
                    "end_date": {
                        "type": "string",
                        "description": "End date in YYYY-MM-DD format"
                    },
                    "working_days": {
                        "type": "integer",
                        "description": "Number of working days"
                    }
                },
                "required": ["user_id", "leave_type", "start_date", "end_date", "working_days"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "submit_leave_application",
            "description": "Submit a validated leave application to the database. Only use this after getting user confirmation. This will create the application and update leave balances.",
            "parameters": {
                "type": "object",
                "properties": {
                    "user_id": {
                        "type": "integer",
                        "description": "The ID of the user"
                    },
                    "leave_type": {
                        "type": "string",
                        "enum": ["annual", "sick", "personal"],
                        "description": "Type of leave"
                    },
                    "start_date": {
                        "type": "string",
                        "description": "Start date in YYYY-MM-DD format"
                    },
                    "end_date": {
                        "type": "string",
                        "description": "End date in YYYY-MM-DD format"
                    },
                    "working_days": {
                        "type": "integer",
                        "description": "Number of working days"
                    },
                    "reason": {
                        "type": "string",
                        "description": "Reason for leave"
                    }
                },
                "required": ["user_id", "leave_type", "start_date", "end_date", "working_days", "reason"]
            }
        }
    }
]

"""
Leave Management Tools
Tools for querying and managing leave data
"""

from sqlalchemy.orm import Session
from backend.database.models import LeaveBalance, LeaveApplication, User
from datetime import datetime
from typing import Optional


def get_leave_balance_tool(user_id: int, year: Optional[int] = None, db: Session = None) -> dict:
    """
    Get leave balance for a user.
    
    This tool retrieves the current leave balance including total, used, pending, and remaining days.
    
    Args:
        user_id: The ID of the user
        year: The year to get balance for (defaults to current year)
        db: Database session (injected by framework)
        
    Returns:
        dict with leave balance information
        
    Example:
        {"annual": {"total": 20, "used": 8, "remaining": 12}, ...}
    """
    if db is None:
        raise ValueError("Database session is required")
    
    if year is None:
        year = datetime.now().year
    
    # Get user
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        return {
            "success": False,
            "error": f"User with ID {user_id} not found"
        }
    
    # Get all leave balances for the year
    balances = db.query(LeaveBalance).filter(
        LeaveBalance.user_id == user_id,
        LeaveBalance.year == year
    ).all()
    
    if not balances:
        return {
            "success": False,
            "error": f"No leave balances found for user {user.full_name} in year {year}"
        }
    
    # Format response
    result = {
        "success": True,
        "user_name": user.full_name,
        "employee_id": user.employee_id,
        "year": year,
        "balances": {}
    }
    
    for balance in balances:
        result["balances"][balance.leave_type] = {
            "total_days": float(balance.total_days),
            "used_days": float(balance.used_days),
            "pending_days": float(balance.pending_days),
            "remaining_days": float(balance.remaining_days)
        }
    
    return result


def get_leave_history_tool(user_id: int, limit: int = 10, status: Optional[str] = None, db: Session = None) -> dict:
    """
    Get leave application history for a user.
    
    This tool retrieves past and pending leave applications.
    
    Args:
        user_id: The ID of the user
        limit: Maximum number of applications to return (default 10)
        status: Filter by status: 'pending', 'approved', 'rejected', or None for all
        db: Database session (injected by framework)
        
    Returns:
        dict with list of leave applications
        
    Example:
        {"applications": [{"application_number": "LA-2026-001", ...}]}
    """
    if db is None:
        raise ValueError("Database session is required")
    
    # Get user
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        return {
            "success": False,
            "error": f"User with ID {user_id} not found"
        }
    
    # Build query
    query = db.query(LeaveApplication).filter(LeaveApplication.user_id == user_id)
    
    if status:
        query = query.filter(LeaveApplication.status == status.lower())
    
    # Get applications, most recent first
    applications = query.order_by(LeaveApplication.applied_at.desc()).limit(limit).all()
    
    if not applications:
        return {
            "success": True,
            "user_name": user.full_name,
            "applications": [],
            "message": "No leave applications found"
        }
    
    # Format response
    result = {
        "success": True,
        "user_name": user.full_name,
        "employee_id": user.employee_id,
        "total_found": len(applications),
        "applications": []
    }
    
    for app in applications:
        result["applications"].append({
            "application_number": app.application_number,
            "leave_type": app.leave_type,
            "start_date": app.start_date.strftime("%Y-%m-%d"),
            "end_date": app.end_date.strftime("%Y-%m-%d"),
            "total_days": float(app.total_days),
            "reason": app.reason,
            "status": app.status,
            "applied_at": app.applied_at.strftime("%Y-%m-%d %H:%M")
        })
    
    return result


# Tool schemas for Azure OpenAI function calling
LEAVE_TOOLS_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_leave_balance",
            "description": "Get the current leave balance for a user including total, used, pending, and remaining days for each leave type (annual, sick, personal). Use this when the user asks about their leave balance, remaining days, or how many days they have left.",
            "parameters": {
                "type": "object",
                "properties": {
                    "user_id": {
                        "type": "integer",
                        "description": "The ID of the user to get balance for"
                    },
                    "year": {
                        "type": "integer",
                        "description": "The year to get balance for (optional, defaults to current year)"
                    }
                },
                "required": ["user_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_leave_history",
            "description": "Get the leave application history for a user including past and pending applications. Use this when the user asks about their leave history, previous applications, pending requests, or past leaves.",
            "parameters": {
                "type": "object",
                "properties": {
                    "user_id": {
                        "type": "integer",
                        "description": "The ID of the user to get history for"
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of applications to return (default 10)"
                    },
                    "status": {
                        "type": "string",
                        "enum": ["pending", "approved", "rejected"],
                        "description": "Filter by application status (optional)"
                    }
                },
                "required": ["user_id"]
            }
        }
    }
]

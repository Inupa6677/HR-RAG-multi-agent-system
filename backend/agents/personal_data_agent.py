"""
Personal Data Agent
Handles queries about user's personal leave data (no LLM needed - just database queries)
"""

from sqlalchemy.orm import Session
from backend.database.models import User, LeaveBalance, LeaveApplication
from datetime import datetime


class PersonalDataAgent:
    """Agent for retrieving and formatting user's personal leave data"""
    
    @staticmethod
    def get_leave_balance(user_id: int, db: Session) -> str:
        """
        Get user's leave balance - no LLM tokens used!
        
        Args:
            user_id: User's database ID
            db: Database session
            
        Returns:
            Formatted string with leave balance information
        """
        user = db.query(User).filter(User.id == user_id).first()
        if not user:
            return "Sorry, I couldn't find your user information."
        
        # Get current year
        current_year = datetime.now().year
        
        # Get all leave balances for current year
        balances = db.query(LeaveBalance).filter(
            LeaveBalance.user_id == user_id,
            LeaveBalance.year == current_year
        ).all()
        
        if not balances:
            return f"Hi {user.full_name}! You don't have any leave balances set up for {current_year} yet."
        
        # Format response
        response = f"Hi {user.full_name}! Here's your leave balance for {current_year}:\n\n"
        
        for balance in balances:
            leave_type = balance.leave_type.replace('_', ' ').title()
            response += f"{leave_type}:\n"
            response += f"  - Total: {balance.total_days} days\n"
            response += f"  - Used: {balance.used_days} days\n"
            response += f"  - Pending: {balance.pending_days} days\n"
            response += f"  - Remaining: {balance.remaining_days} days\n\n"
        
        return response.strip()
    
    @staticmethod
    def get_leave_history(user_id: int, db: Session) -> str:
        """
        Get user's leave application history - no LLM tokens used!
        
        Args:
            user_id: User's database ID
            db: Database session
            
        Returns:
            Formatted string with leave history
        """
        user = db.query(User).filter(User.id == user_id).first()
        if not user:
            return "Sorry, I couldn't find your user information."
        
        # Get all leave applications
        applications = db.query(LeaveApplication).filter(
            LeaveApplication.user_id == user_id
        ).order_by(LeaveApplication.applied_at.desc()).all()
        
        if not applications:
            return f"Hi {user.full_name}! You haven't applied for any leave yet."
        
        # Format response
        response = f"Hi {user.full_name}! Here's your leave history:\n\n"
        
        for app in applications:
            status_symbol = {
                'pending': '[PENDING]',
                'approved': '[APPROVED]',
                'rejected': '[REJECTED]'
            }.get(app.status, '[' + app.status.upper() + ']')
            
            leave_type = app.leave_type.replace('_', ' ').title()
            response += f"{status_symbol} {app.application_number}\n"
            response += f"  - Type: {leave_type}\n"
            response += f"  - Duration: {app.start_date.strftime('%Y-%m-%d')} to {app.end_date.strftime('%Y-%m-%d')} ({app.total_days} days)\n"
            if app.reason:
                response += f"  - Reason: {app.reason}\n"
            response += f"  - Applied: {app.applied_at.strftime('%Y-%m-%d %H:%M')}\n\n"
        
        return response.strip()

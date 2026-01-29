"""
SQLAlchemy Database Models
"""
from sqlalchemy import Column, Integer, String, DateTime, Numeric, ForeignKey, Date, Text
from sqlalchemy.orm import relationship
from datetime import datetime
from backend.database.connection import Base

class User(Base):
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True, index=True)
    employee_id = Column(String(20), unique=True, nullable=False)
    email = Column(String(255), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    full_name = Column(String(255), nullable=False)
    department = Column(String(100))
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    leave_balances = relationship("LeaveBalance", back_populates="user")
    leave_applications = relationship("LeaveApplication", back_populates="user")


class LeaveBalance(Base):
    __tablename__ = "leave_balances"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    year = Column(Integer, nullable=False)
    leave_type = Column(String(50), nullable=False)  # 'annual', 'sick', 'personal'
    total_days = Column(Numeric(5, 1), nullable=False)
    used_days = Column(Numeric(5, 1), default=0)
    pending_days = Column(Numeric(5, 1), default=0)
    
    # Relationship
    user = relationship("User", back_populates="leave_balances")
    
    @property
    def remaining_days(self):
        return float(self.total_days) - float(self.used_days) - float(self.pending_days)


class LeaveApplication(Base):
    __tablename__ = "leave_applications"
    
    id = Column(Integer, primary_key=True, index=True)
    application_number = Column(String(20), unique=True, nullable=False)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    leave_type = Column(String(50), nullable=False)
    start_date = Column(Date, nullable=False)
    end_date = Column(Date, nullable=False)
    total_days = Column(Numeric(5, 1), nullable=False)
    reason = Column(Text)
    status = Column(String(20), default='pending')  # 'pending', 'approved', 'rejected', 'cancelled'
    applied_at = Column(DateTime, default=datetime.utcnow)
    approved_at = Column(DateTime)
    comments = Column(Text)
    
    # Relationship
    user = relationship("User", back_populates="leave_applications")

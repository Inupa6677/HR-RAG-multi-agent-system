"""
Seed Database with Test Data
"""
from sqlalchemy.orm import Session
from backend.database.connection import engine, SessionLocal, Base
from backend.database.models import User, LeaveBalance, LeaveApplication
from datetime import datetime, date
import hashlib

def hash_password(password: str) -> str:
    """Simple password hashing for demo purposes"""
    return hashlib.sha256(password.encode()).hexdigest()

def create_tables():
    """Create all tables"""
    print("Creating tables...")
    Base.metadata.create_all(bind=engine)
    print("✅ Tables created")

def seed_users(db: Session):
    """Create test users"""
    print("\nSeeding users...")
    
    users_data = [
        {
            "employee_id": "EMP001",
            "email": "john@company.com",
            "password": "password123",
            "full_name": "John Doe",
            "department": "Engineering"
        },
        {
            "employee_id": "EMP002",
            "email": "jane@company.com",
            "password": "password123",
            "full_name": "Jane Smith",
            "department": "HR"
        },
        {
            "employee_id": "EMP003",
            "email": "bob@company.com",
            "password": "password123",
            "full_name": "Bob Wilson",
            "department": "Sales"
        }
    ]
    
    for user_data in users_data:
        # Check if user exists
        existing = db.query(User).filter(User.email == user_data["email"]).first()
        if existing:
            print(f"   User {user_data['email']} already exists, skipping...")
            continue
        
        # Create user
        user = User(
            employee_id=user_data["employee_id"],
            email=user_data["email"],
            password_hash=hash_password(user_data["password"]),
            full_name=user_data["full_name"],
            department=user_data["department"]
        )
        db.add(user)
        print(f"   ✅ Created user: {user_data['email']}")
    
    db.commit()

def seed_leave_balances(db: Session):
    """Create leave balances for users"""
    print("\nSeeding leave balances...")
    
    balances_data = [
        # John's balances
        {"employee_id": "EMP001", "year": 2026, "leave_type": "annual", "total": 20, "used": 8},
        {"employee_id": "EMP001", "year": 2026, "leave_type": "sick", "total": 10, "used": 2},
        {"employee_id": "EMP001", "year": 2026, "leave_type": "personal", "total": 5, "used": 1},
        # Jane's balances
        {"employee_id": "EMP002", "year": 2026, "leave_type": "annual", "total": 20, "used": 5},
        {"employee_id": "EMP002", "year": 2026, "leave_type": "sick", "total": 10, "used": 1},
        # Bob's balances
        {"employee_id": "EMP003", "year": 2026, "leave_type": "annual", "total": 20, "used": 12},
        {"employee_id": "EMP003", "year": 2026, "leave_type": "sick", "total": 10, "used": 3},
    ]
    
    for balance_data in balances_data:
        user = db.query(User).filter(User.employee_id == balance_data["employee_id"]).first()
        if not user:
            continue
        
        # Check if balance exists
        existing = db.query(LeaveBalance).filter(
            LeaveBalance.user_id == user.id,
            LeaveBalance.year == balance_data["year"],
            LeaveBalance.leave_type == balance_data["leave_type"]
        ).first()
        
        if existing:
            continue
        
        balance = LeaveBalance(
            user_id=user.id,
            year=balance_data["year"],
            leave_type=balance_data["leave_type"],
            total_days=balance_data["total"],
            used_days=balance_data["used"]
        )
        db.add(balance)
        print(f"   ✅ Created {balance_data['leave_type']} balance for {user.full_name}")
    
    db.commit()

def seed_leave_applications(db: Session):
    """Create sample leave applications"""
    print("\nSeeding leave applications...")
    
    applications_data = [
        {
            "employee_id": "EMP001",
            "app_number": "LA-2025-042",
            "leave_type": "annual",
            "start_date": date(2025, 12, 20),
            "end_date": date(2025, 12, 22),
            "total_days": 3,
            "reason": "Christmas vacation",
            "status": "approved"
        },
        {
            "employee_id": "EMP001",
            "app_number": "LA-2026-001",
            "leave_type": "annual",
            "start_date": date(2026, 2, 10),
            "end_date": date(2026, 2, 12),
            "total_days": 3,
            "reason": "Personal matters",
            "status": "pending"
        },
        {
            "employee_id": "EMP002",
            "app_number": "LA-2025-038",
            "leave_type": "annual",
            "start_date": date(2025, 11, 15),
            "end_date": date(2025, 11, 17),
            "total_days": 3,
            "reason": "Family trip",
            "status": "approved"
        }
    ]
    
    for app_data in applications_data:
        user = db.query(User).filter(User.employee_id == app_data["employee_id"]).first()
        if not user:
            continue
        
        # Check if exists
        existing = db.query(LeaveApplication).filter(
            LeaveApplication.application_number == app_data["app_number"]
        ).first()
        
        if existing:
            continue
        
        application = LeaveApplication(
            application_number=app_data["app_number"],
            user_id=user.id,
            leave_type=app_data["leave_type"],
            start_date=app_data["start_date"],
            end_date=app_data["end_date"],
            total_days=app_data["total_days"],
            reason=app_data["reason"],
            status=app_data["status"]
        )
        db.add(application)
        print(f"   ✅ Created application {app_data['app_number']} for {user.full_name}")
    
    db.commit()

def main():
    """Main seeding function"""
    print("=" * 80)
    print("DATABASE SETUP & SEEDING")
    print("=" * 80)
    
    # Create tables
    create_tables()
    
    # Create session
    db = SessionLocal()
    
    try:
        # Seed data
        seed_users(db)
        seed_leave_balances(db)
        seed_leave_applications(db)
        
        print("\n" + "=" * 80)
        print("✅ DATABASE SEEDING COMPLETE!")
        print("=" * 80)
        print("\nTest Users Created:")
        print("  • john@company.com / password123")
        print("  • jane@company.com / password123")
        print("  • bob@company.com / password123")
        print("\nYou can now login with these credentials!")
        print("=" * 80)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        db.rollback()
    finally:
        db.close()

if __name__ == "__main__":
    main()

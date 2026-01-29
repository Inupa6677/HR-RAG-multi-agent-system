"""
Extended Test Data Seeding Script
Adds realistic test data for multi-agent system development

Run this AFTER the initial seed_data.py
"""

from backend.database.connection import SessionLocal, engine
from backend.database.models import User, LeaveBalance, LeaveApplication, Base
from datetime import datetime, timedelta
import hashlib


def hash_password(password: str) -> str:
    """Hash password using SHA256"""
    return hashlib.sha256(password.encode()).hexdigest()


def seed_additional_users(db):
    """Add more users for diverse testing scenarios"""
    
    additional_users = [
        {
            "employee_id": "EMP004",
            "email": "sarah@company.com",
            "password_hash": hash_password("password123"),
            "full_name": "Sarah Johnson",
            "department": "Marketing"
        },
        {
            "employee_id": "EMP005",
            "email": "mike@company.com",
            "password_hash": hash_password("password123"),
            "full_name": "Mike Chen",
            "department": "Engineering"
        },
        {
            "employee_id": "EMP006",
            "email": "lisa@company.com",
            "password_hash": hash_password("password123"),
            "full_name": "Lisa Williams",
            "department": "Finance"
        }
    ]
    
    created_users = []
    for user_data in additional_users:
        # Check if user already exists
        existing = db.query(User).filter(User.email == user_data["email"]).first()
        if existing:
            print(f"⏭️  User {user_data['email']} already exists, skipping")
            created_users.append(existing)
            continue
        
        user = User(**user_data)
        db.add(user)
        db.flush()  # Get the ID without committing
        created_users.append(user)
        print(f"✅ Created user: {user.email} ({user.full_name})")
    
    db.commit()
    return created_users


def seed_additional_leave_balances(db, users):
    """Add leave balances for new users"""
    
    current_year = 2026
    
    # Sarah (Marketing) - New employee, full balance
    sarah = next(u for u in users if u.email == "sarah@company.com")
    balances_sarah = [
        {"user_id": sarah.id, "year": current_year, "leave_type": "annual", 
         "total_days": 20, "used_days": 0, "pending_days": 0},
        {"user_id": sarah.id, "year": current_year, "leave_type": "sick", 
         "total_days": 10, "used_days": 0, "pending_days": 0}
    ]
    
    # Mike (Engineering) - Mid-year, some used
    mike = next(u for u in users if u.email == "mike@company.com")
    balances_mike = [
        {"user_id": mike.id, "year": current_year, "leave_type": "annual", 
         "total_days": 20, "used_days": 5, "pending_days": 3},
        {"user_id": mike.id, "year": current_year, "leave_type": "sick", 
         "total_days": 10, "used_days": 1, "pending_days": 0},
        {"user_id": mike.id, "year": current_year, "leave_type": "personal", 
         "total_days": 5, "used_days": 2, "pending_days": 0}
    ]
    
    # Lisa (Finance) - Heavy user, low balance
    lisa = next(u for u in users if u.email == "lisa@company.com")
    balances_lisa = [
        {"user_id": lisa.id, "year": current_year, "leave_type": "annual", 
         "total_days": 20, "used_days": 15, "pending_days": 2},
        {"user_id": lisa.id, "year": current_year, "leave_type": "sick", 
         "total_days": 10, "used_days": 6, "pending_days": 0}
    ]
    
    all_balances = balances_sarah + balances_mike + balances_lisa
    
    for balance_data in all_balances:
        # Check if balance already exists
        existing = db.query(LeaveBalance).filter(
            LeaveBalance.user_id == balance_data["user_id"],
            LeaveBalance.year == balance_data["year"],
            LeaveBalance.leave_type == balance_data["leave_type"]
        ).first()
        
        if existing:
            print(f"⏭️  Balance already exists for user {balance_data['user_id']}, skipping")
            continue
        
        balance = LeaveBalance(**balance_data)
        db.add(balance)
        user_name = next(u.full_name for u in users if u.id == balance_data["user_id"])
        print(f"✅ Created {balance.leave_type} balance for {user_name}")
    
    db.commit()


def seed_additional_leave_applications(db):
    """Add diverse leave applications for testing"""
    
    # Get all users
    users = db.query(User).all()
    user_map = {u.email: u for u in users}
    
    # Define diverse applications
    applications = [
        # John - Past approved annual leave
        {
            "application_number": "LA-2025-035",
            "user_id": user_map["john@company.com"].id,
            "leave_type": "annual",
            "start_date": datetime(2025, 11, 15).date(),
            "end_date": datetime(2025, 11, 17).date(),
            "total_days": 3,
            "reason": "Family vacation",
            "status": "approved",
            "applied_at": datetime(2025, 10, 20, 14, 30)
        },
        # Jane - Recent sick leave (approved)
        {
            "application_number": "LA-2026-002",
            "user_id": user_map["jane@company.com"].id,
            "leave_type": "sick",
            "start_date": datetime(2026, 1, 15).date(),
            "end_date": datetime(2026, 1, 16).date(),
            "total_days": 2,
            "reason": "Medical appointment",
            "status": "approved",
            "applied_at": datetime(2026, 1, 14, 9, 15)
        },
        # Bob - Rejected leave (conflict)
        {
            "application_number": "LA-2025-048",
            "user_id": user_map["bob@company.com"].id,
            "leave_type": "annual",
            "start_date": datetime(2025, 12, 15).date(),
            "end_date": datetime(2025, 12, 20).date(),
            "total_days": 6,
            "reason": "Holiday travel",
            "status": "rejected",
            "applied_at": datetime(2025, 11, 25, 16, 45)
        },
        # Sarah - Pending application (future)
        {
            "application_number": "LA-2026-003",
            "user_id": user_map["sarah@company.com"].id,
            "leave_type": "annual",
            "start_date": datetime(2026, 3, 10).date(),
            "end_date": datetime(2026, 3, 14).date(),
            "total_days": 5,
            "reason": "Spring break",
            "status": "pending",
            "applied_at": datetime(2026, 1, 28, 10, 0)
        },
        # Mike - Pending sick leave
        {
            "application_number": "LA-2026-004",
            "user_id": user_map["mike@company.com"].id,
            "leave_type": "sick",
            "start_date": datetime(2026, 2, 5).date(),
            "end_date": datetime(2026, 2, 5).date(),
            "total_days": 1,
            "reason": "Doctor appointment",
            "status": "pending",
            "applied_at": datetime(2026, 1, 27, 14, 20)
        },
        # Mike - Approved personal leave
        {
            "application_number": "LA-2025-050",
            "user_id": user_map["mike@company.com"].id,
            "leave_type": "personal",
            "start_date": datetime(2025, 12, 28).date(),
            "end_date": datetime(2025, 12, 29).date(),
            "total_days": 2,
            "reason": "Personal matters",
            "status": "approved",
            "applied_at": datetime(2025, 12, 10, 11, 30)
        },
        # Lisa - Multiple approved leaves
        {
            "application_number": "LA-2025-028",
            "user_id": user_map["lisa@company.com"].id,
            "leave_type": "annual",
            "start_date": datetime(2025, 8, 1).date(),
            "end_date": datetime(2025, 8, 10).date(),
            "total_days": 10,
            "reason": "Summer vacation",
            "status": "approved",
            "applied_at": datetime(2025, 6, 15, 9, 0)
        },
        {
            "application_number": "LA-2025-045",
            "user_id": user_map["lisa@company.com"].id,
            "leave_type": "annual",
            "start_date": datetime(2025, 11, 25).date(),
            "end_date": datetime(2025, 11, 29).date(),
            "total_days": 5,
            "reason": "Thanksgiving",
            "status": "approved",
            "applied_at": datetime(2025, 10, 30, 15, 45)
        },
        {
            "application_number": "LA-2026-005",
            "user_id": user_map["lisa@company.com"].id,
            "leave_type": "sick",
            "start_date": datetime(2026, 1, 20).date(),
            "end_date": datetime(2026, 1, 22).date(),
            "total_days": 3,
            "reason": "Flu",
            "status": "approved",
            "applied_at": datetime(2026, 1, 19, 8, 30)
        },
        # Bob - Recent approved leave
        {
            "application_number": "LA-2026-006",
            "user_id": user_map["bob@company.com"].id,
            "leave_type": "annual",
            "start_date": datetime(2026, 2, 14).date(),
            "end_date": datetime(2026, 2, 16).date(),
            "total_days": 3,
            "reason": "Long weekend",
            "status": "pending",
            "applied_at": datetime(2026, 1, 28, 11, 15)
        },
        # John - Future pending
        {
            "application_number": "LA-2026-007",
            "user_id": user_map["john@company.com"].id,
            "leave_type": "annual",
            "start_date": datetime(2026, 4, 7).date(),
            "end_date": datetime(2026, 4, 11).date(),
            "total_days": 5,
            "reason": "Easter holiday",
            "status": "pending",
            "applied_at": datetime(2026, 1, 28, 13, 0)
        },
        # Jane - Sick leave approved
        {
            "application_number": "LA-2025-041",
            "user_id": user_map["jane@company.com"].id,
            "leave_type": "sick",
            "start_date": datetime(2025, 12, 5).date(),
            "end_date": datetime(2025, 12, 6).date(),
            "total_days": 2,
            "reason": "Cold",
            "status": "approved",
            "applied_at": datetime(2025, 12, 4, 16, 0)
        }
    ]
    
    for app_data in applications:
        # Check if application already exists
        existing = db.query(LeaveApplication).filter(
            LeaveApplication.application_number == app_data["application_number"]
        ).first()
        
        if existing:
            print(f"⏭️  Application {app_data['application_number']} already exists, skipping")
            continue
        
        application = LeaveApplication(**app_data)
        db.add(application)
        user_name = next(u.full_name for u in users if u.id == app_data["user_id"])
        print(f"✅ Created application {application.application_number} for {user_name}")
    
    db.commit()


def main():
    """Run all seeding functions"""
    print("\n" + "="*60)
    print("EXTENDED TEST DATA SEEDING")
    print("="*60 + "\n")
    
    db = SessionLocal()
    
    try:
        print("Step 1: Adding more users...")
        print("-" * 60)
        new_users = seed_additional_users(db)
        
        print("\nStep 2: Adding leave balances for new users...")
        print("-" * 60)
        seed_additional_leave_balances(db, new_users)
        
        print("\nStep 3: Adding diverse leave applications...")
        print("-" * 60)
        seed_additional_leave_applications(db)
        
        print("\n" + "="*60)
        print("EXTENDED TEST DATA SEEDING COMPLETE!")
        print("="*60)
        print("\n📊 Summary:")
        print(f"   Total Users: {db.query(User).count()}")
        print(f"   Total Leave Balances: {db.query(LeaveBalance).count()}")
        print(f"   Total Leave Applications: {db.query(LeaveApplication).count()}")
        print("\n🔐 Test Accounts:")
        print("   - john@company.com / password123 (Engineering)")
        print("   - jane@company.com / password123 (HR)")
        print("   - bob@company.com / password123 (Sales)")
        print("   - sarah@company.com / password123 (Marketing) - NEW")
        print("   - mike@company.com / password123 (Engineering) - NEW")
        print("   - lisa@company.com / password123 (Finance) - NEW")
        print("\n✅ Ready for Phase 1 development!\n")
        
    except Exception as e:
        print(f"\n❌ Error during seeding: {e}")
        db.rollback()
        raise
    finally:
        db.close()


if __name__ == "__main__":
    main()

"""Dataset loading and population script."""
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../../")

from sqlalchemy.orm import Session
from app.database import engine, SessionLocal, Base
from app.config import get_settings
from ml.data.data_loader import load_records_with_validation
from app.crud.roasts import create_roasting_batch

settings = get_settings()


def init_database():
    """Initialize database tables."""
    print("Initializing database tables...")
    Base.metadata.create_all(bind=engine)
    print("✓ Database tables created")


def load_coffee_dataset():
    """Load and populate coffee roasting dataset into PostgreSQL."""
    dataset_path = "coffee_roasting_dataset.json"
    
    print(f"Loading dataset from {dataset_path}...")
    valid_records, invalid_records = load_records_with_validation(dataset_path)
    
    if invalid_records:
        print(f"\n⚠ Warning: {len(invalid_records)} invalid records skipped")
        for record in invalid_records[:3]:
            print(f"  - Record {record['record_id']}: {record['errors'][:100]}...")
    
    if not valid_records:
        print("✗ No valid records to load!")
        return 0
    
    # Insert into database
    print(f"\nInserting {len(valid_records)} records into PostgreSQL...")
    db: Session = SessionLocal()
    count = 0
    
    try:
        for idx, record in enumerate(valid_records):
            try:
                create_roasting_batch(db, record)
                count += 1
                
                if (idx + 1) % 500 == 0:
                    print(f"  Inserted {idx + 1} records...")
                    
            except Exception as e:
                print(f"  ✗ Error inserting record {idx}: {e}")
                db.rollback()
                
    finally:
        db.close()
    
    print(f"✓ Successfully loaded {count}/{len(valid_records)} records")
    
    # Verify
    db = SessionLocal()
    from app.crud.roasts import get_roasting_batches_count
    total = get_roasting_batches_count(db)
    db.close()
    
    print(f"✓ Total records in database: {total}")
    
    return count


def main():
    """Main entry point."""
    print("=" * 60)
    print("Mr Roaster — Dataset Loading")
    print("=" * 60)
    
    try:
        # Initialize DB
        init_database()
        
        # Load dataset
        loaded_count = load_coffee_dataset()
        
        if loaded_count > 0:
            print("\n✓ Dataset loading complete!")
            return 0
        else:
            print("\n✗ Dataset loading failed!")
            return 1
            
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)

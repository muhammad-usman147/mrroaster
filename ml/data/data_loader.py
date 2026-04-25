"""Data loading and dataset validation."""
import json
from typing import List, Dict, Any
from pathlib import Path
from pydantic import ValidationError
from app.schemas.roast import RoastingBatchCreate


def load_json_dataset(file_path: str | Path) -> Dict[str, Any]:
    """
    Load coffee roasting dataset from JSON file.
    
    Args:
        file_path: Path to JSON dataset file
        
    Returns:
        Dict with 'metadata' and 'data' keys
        
    Raises:
        FileNotFoundError: If file doesn't exist
        json.JSONDecodeError: If JSON is invalid
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
    
    with open(file_path, "r") as f:
        data = json.load(f)
    
    print(f"✓ Loaded dataset from {file_path}")
    print(f"  Total records: {len(data.get('data', []))}")
    print(f"  Metadata: {data.get('metadata', {})}")
    
    return data


def validate_dataset_schema(data: Dict[str, Any]) -> tuple[bool, List[str]]:
    """
    Validate that dataset records match RoastingBatchCreate schema.
    
    Args:
        data: Dataset dict with 'data' key containing list of records
        
    Returns:
        Tuple of (is_valid, list of error messages)
    """
    records = data.get("data", [])
    errors = []
    
    print(f"Validating {len(records)} records against schema...")
    
    for idx, record in enumerate(records):
        try:
            # Remove 'id' field if present (not part of create schema)
            record_copy = {k: v for k, v in record.items() if k != "id"}
            
            # Validate against Pydantic schema
            RoastingBatchCreate(**record_copy)
            
        except ValidationError as e:
            errors.append(f"Record {idx} (id={record.get('id')}): {e.error_count()} validation errors")
            # Uncomment for detailed error output:
            # errors.append(str(e))
    
    is_valid = len(errors) == 0
    
    if is_valid:
        print(f"✓ All {len(records)} records validated successfully")
    else:
        print(f"✗ Validation failed: {len(errors)} records with errors")
        for error in errors[:5]:  # Show first 5 errors
            print(f"  - {error}")
        if len(errors) > 5:
            print(f"  ... and {len(errors) - 5} more")
    
    return is_valid, errors


def transform_record_to_schema(record: Dict[str, Any]) -> Dict[str, Any]:
    """
    Transform raw dataset record to match RoastingBatchCreate schema.
    
    Handles field mapping and structure alignment.
    """
    # Ensure nested objects exist
    record_copy = record.copy()
    
    # Remove 'id' if present (will be auto-generated)
    record_copy.pop("id", None)
    
    return record_copy


def load_records_with_validation(
    file_path: str | Path,
) -> tuple[List[RoastingBatchCreate], List[Dict]]:
    """
    Load records from JSON file with validation and error handling.
    
    Returns:
        Tuple of (valid_records as Pydantic models, invalid_records list)
    """
    # Load JSON
    data = load_json_dataset(file_path)
    records = data.get("data", [])
    
    valid_records = []
    invalid_records = []
    
    print(f"\nProcessing {len(records)} records...")
    
    for idx, record in enumerate(records):
        try:
            # Transform and validate
            transformed = transform_record_to_schema(record)
            validated_record = RoastingBatchCreate(**transformed)
            valid_records.append(validated_record)
            
            if (idx + 1) % 500 == 0:
                print(f"  Processed {idx + 1} records...")
                
        except ValidationError as e:
            invalid_records.append({
                "original_index": idx,
                "record_id": record.get("id"),
                "errors": str(e),
            })
    
    print(f"✓ Processing complete:")
    print(f"  Valid records: {len(valid_records)}")
    print(f"  Invalid records: {len(invalid_records)}")
    
    return valid_records, invalid_records

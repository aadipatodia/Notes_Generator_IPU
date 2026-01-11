import chromadb
from dotenv import load_dotenv
import os

load_dotenv()

# Configuration
db_path = "./topper_golden_library"
current_subject_id = "TCSE-601"

def verify():
    # 1. Connect to the persistent DB created in Step 3
    if not os.path.exists(db_path):
        print(f"Error: Database not found at {db_path}")
        return

    client = chromadb.PersistentClient(path=db_path)
    
    # Check if our specific subject collection exists
    collection_name = f"{current_subject_id}_Collection"
    try:
        collection = client.get_collection(name=collection_name)
    except Exception:
        print(f"Error: Collection '{collection_name}' not found.")
        return

    # 2. Total Count Check
    total_chunks = collection.count()
    print(f"--- Library Audit: {current_subject_id} ---")
    print(f"Total Atomic Chunks Ingested: {total_chunks}")

    # 3. Unit Distribution Analysis
    # We retrieve all metadata to count how many chunks fell into which unit
    results = collection.get(include=["metadatas"])
    metadatas = results["metadatas"]

    unit_counts = {
        "Unit_01": 0,
        "Unit_02": 0,
        "Unit_03": 0,
        "Unit_04": 0,
        "Noise/Chatty": 0
    }

    for meta in metadatas:
        u_id = str(meta.get("unit_id", ""))
        if "Unit_01" in u_id or "UNIT I" in u_id:
            unit_counts["Unit_01"] += 1
        elif "Unit_02" in u_id or "UNIT II" in u_id:
            unit_counts["Unit_02"] += 1
        elif "Unit_03" in u_id or "UNIT III" in u_id:
            unit_counts["Unit_03"] += 1
        elif "Unit_04" in u_id or "UNIT IV" in u_id:
            unit_counts["Unit_04"] += 1
        else:
            unit_counts["Noise/Chatty"] += 1

    print("\n--- Unit Distribution (Benchmark for 90+ Quality) ---")
    for unit, count in unit_counts.items():
        percentage = (count / total_chunks) * 100 if total_chunks > 0 else 0
        print(f"{unit}: {count} chunks ({percentage:.1f}%)")

    # 4. Spot Check for "Chatty" Noise
    print("\n--- Spot Check (First 3 Chunks) ---")
    for i in range(min(3, len(metadatas))):
        print(f"Chunk {i+1} Tag: {metadatas[i].get('unit_id')}")

if __name__ == "__main__":
    verify()
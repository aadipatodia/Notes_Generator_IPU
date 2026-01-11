import chromadb
import re

db_path = "./topper_golden_library"
current_subject_id = "TCSE-601"

def clean_tags():
    client = chromadb.PersistentClient(path=db_path)
    collection = client.get_collection(name=f"{current_subject_id}_Collection")
    
    results = collection.get(include=["metadatas"])
    ids = results["ids"]
    metadatas = results["metadatas"]
    
    print(f"Sanitizing {len(ids)} chunks...")
    updated_metadatas = []
    recovered_counts = {"Unit_01": 0, "Unit_02": 0, "Unit_03": 0, "Unit_04": 0, "Noise": 0}

    for meta in metadatas:
        u_id = str(meta.get("unit_id", "")).upper()
        
        # 1. Standardize formatting using Regex
        if re.search(r'UNIT[_\s-]*0?1|UNIT I\b', u_id):
            meta["unit_id"] = "Unit_01"
            recovered_counts["Unit_01"] += 1
        elif re.search(r'UNIT[_\s-]*0?2|UNIT II\b', u_id):
            meta["unit_id"] = "Unit_02"
            recovered_counts["Unit_02"] += 1
        elif re.search(r'UNIT[_\s-]*0?3|UNIT III\b', u_id):
            meta["unit_id"] = "Unit_03"
            recovered_counts["Unit_03"] += 1
        elif re.search(r'UNIT[_\s-]*0?4|UNIT IV\b', u_id):
            meta["unit_id"] = "Unit_04"
            recovered_counts["Unit_04"] += 1
        else:
            meta["unit_id"] = "Noise"
            recovered_counts["Noise"] += 1
            
        updated_metadatas.append(meta)

    # Bulk update the database
    collection.update(ids=ids, metadatas=updated_metadatas)
    print("\n--- Recovery Report ---")
    for unit, count in recovered_counts.items():
        print(f"{unit}: {count}")

if __name__ == "__main__":
    clean_tags()
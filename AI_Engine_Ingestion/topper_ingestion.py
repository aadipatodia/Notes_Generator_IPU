import os
import re
import asyncio
from typing import Any, Dict
from pydantic import Field
from dotenv import load_dotenv
import chromadb

# --- CORRECT IMPORTS FOR 0.14.x ---
from llama_index.core import SimpleDirectoryReader
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.extractors import BaseExtractor
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding

load_dotenv()

# --- STEP 1: COLLECTIVE DNA DISTILLER ---
def extract_collective_dna(folder_path: str) -> Dict[str, str]:
    dna_samples = {f"Unit_0{i}": [] for i in range(1, 5)}
    
    # Using local reader inside the function for safety
    reader = SimpleDirectoryReader(input_dir=folder_path)
    docs = reader.load_data()
    
    print(f"--- Building Collective DNA for {os.path.basename(folder_path)} ---")
    for doc in docs:
        fname = doc.metadata.get("file_name", "").lower()
        match = re.search(r'(unit|u)[_\s-]*0?([1-4])', fname)
        if match:
            u_tag = f"Unit_0{match.group(2)}"
            dna_samples[u_tag].append(doc.text[:600].strip())

    final_dna = {}
    for unit, samples in dna_samples.items():
        combined = " | ".join(list(set(samples))[:10])
        final_dna[unit] = combined if combined else "No specific reference DNA found."
    return final_dna

# --- STEP 2: REFLECTIVE SMART LIBRARIAN ---
class SmartLibrarian(BaseExtractor):
    subject_id: str = Field(description="Subject Code")
    syllabus_content: str = Field(description="Raw Syllabus Text")
    unit_dna: Dict[str, str] = Field(description="Aggregated samples for each unit")
    llm: Any = Field(description="Gemini Model")

    async def aextract(self, nodes) -> list:
        metadata_list = []
        for i, node in enumerate(nodes):
            raw_fname = node.metadata.get("file_name", "").lower()
            content = node.get_content()[:1200].strip()
            
            if len(content) < 60:
                metadata_list.append({"subject_id": self.subject_id, "unit_id": "Noise", "doc_type": "Metadata_Noise"})
                continue

            match = re.search(r'(unit|u)[_\s-]*0?([1-4])', raw_fname)
            if match:
                unit_id = f"Unit_0{match.group(2)}"
                print(f"[{i+1}/{len(nodes)}] Filename Lock: {unit_id}")
            else:
                prompt = f"""
                [ROLE] High-Precision Classifier for {self.subject_id}
                [TASK] Assign the BEST matching Unit ID using Rating Mechanism.
                
                [SYLLABUS REFERENCE]
                {self.syllabus_content}

                [REFERENCE DNA]
                Unit_01: {self.unit_dna['Unit_01']}
                Unit_02: {self.unit_dna['Unit_02']}
                Unit_03: {self.unit_dna['Unit_03']}
                Unit_04: {self.unit_dna['Unit_04']}

                [CONTENT]
                {content}

                [INSTRUCTIONS]
                1. Score each unit 0-10 against Syllabus and DNA.
                2. If higher unit keywords (II, III, IV) appear, lower units score 0.
                3. Return ONLY the winner Tag (e.g., Unit_04). No prose.
                """
                try:
                    response = await self.llm.acomplete(prompt)
                    unit_id = str(response).strip().split()[-1]
                    print(f"[{i+1}/{len(nodes)}] Rating Match: {unit_id}")
                except Exception:
                    unit_id = "Unit_Unknown"

            metadata_list.append({
                "subject_id": self.subject_id,
                "unit_id": unit_id,
                "doc_type": "Academic_Content"
            })
        return metadata_list

# --- STEP 3: MAIN EXECUTION ---
if __name__ == '__main__':
    subject_code = input("Enter Subject ID: ").strip().upper()
    sub_path = f"raw_data/{subject_code}"
    
    # Initialize Core Tools
    collective_dna = extract_collective_dna(sub_path)
    llm = GoogleGenAI(model="models/gemini-2.0-flash", api_key=os.getenv("GOOGLE_API_KEY"))
    embed = GoogleGenAIEmbedding(model_name="models/text-embedding-004", api_key=os.getenv("GOOGLE_API_KEY"))

    # Vector Store Setup
    db = chromadb.PersistentClient(path="./topper_golden_library")
    collection = db.get_or_create_collection(f"{subject_code}_Collection")
    vector_store = ChromaVectorStore(chroma_collection=collection)

    with open(f"{sub_path}/Syllabus_{subject_code}.txt", "r", encoding="utf-8") as f:
        syllabus = f.read()

    pipeline = IngestionPipeline(
        transformations=[
            SentenceSplitter(chunk_size=512, chunk_overlap=50),
            SmartLibrarian(subject_id=subject_code, syllabus_content=syllabus, unit_dna=collective_dna, llm=llm),
            embed
        ],
        vector_store=vector_store
    )

    print(f"--- Launching Ingestion: {subject_code} ---")
    documents = SimpleDirectoryReader(sub_path).load_data()
    pipeline.run(documents=documents, show_progress=True, num_workers=1)
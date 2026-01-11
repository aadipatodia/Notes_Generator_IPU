import chromadb
import os
from llama_index.llms.google_genai import GoogleGenAI
from dotenv import load_dotenv

load_dotenv()

# --- CONFIG ---
subject_code = "TCSE-601"
db_path = "./topper_golden_library"
llm = GoogleGenAI(model="models/gemini-2.0-flash", api_key=os.getenv("GOOGLE_API_KEY"))

def rescue_noise():
    db = chromadb.PersistentClient(path=db_path)
    collection = db.get_collection(f"{subject_code}_Collection")
    
    # 1. Fetch only the 'Noise' chunks
    results = collection.get(
        where={"unit_id": "Noise"},
        include=["metadatas", "documents"]
    )
    
    ids = results["ids"]
    metadatas = results["metadatas"]
    documents = results["documents"]
    
    if not ids:
        print("No Noise chunks found to rescue.")
        return

    print(f"--- Attempting to rescue {len(ids)} Noise chunks ---")
    
    updated_metadatas = []
    for i in range(len(ids)):
        content = documents[i][:1500]
        
        # AGGRESSIVE RESCUE PROMPT
        prompt = f"""
        [ROLE] Expert Syllabus Auditor
        [CONTENT] {content}
        
        [TASK] This chunk was previously labeled 'Noise'. 
        Look deeper. If there is ANY technical mention of:
        - Statistics: Introduction & Descriptive Statistics- mean, median, mode, variance, and standard deviation. Data Visualization, Introduction to Probability Distributions. Hypothesis testing, Linear Algebra and Population Statistics, Mathematical Methods and Probability Theory, Sampling Distributions and Statistical Inference, Quantitative analysis. -> Unit_01
        - Statistical Modelling: Linear models, regression analysis, analysis of variance, applications in various fields. Gauss-Markov theorem; geometry of least squares, subspace formulation of linear models, orthogonal projections; regression models, factorial experiments, analysis of covariance and model formulae; regression diagnostics, residuals, influence diagnostics, transformations, Box-Cox models, model selection and model building strategies, logistic regression models; Poisson regression models. -> Unit_02
        - Data Analytics: Describe classes of open and closed set. Apply the concept of compactness. Describe Metric space - Metric in Rn. Use the concept of Cauchy sequence, completeness, compactness and connectedness to solve the problems -> Unit_03
        - Advanced concepts in Data Analytics: Describe vector space, subspaces, independence of vectors, basis and dimension. Describe Eigen values, Eigen vectors and related results. -> Unit_04
        
        [RULE] If you find a match, return ONLY the Tag (e.g. Unit_03). 
        If it is truly just a page number or blank, return 'TRASH'.
        """
        
        try:
            response = llm.complete(prompt)
            new_tag = str(response).strip()
            
            if "Unit_" in new_tag:
                metadatas[i]["unit_id"] = new_tag
                print(f"[{i+1}] Rescued as: {new_tag}")
            else:
                metadatas[i]["unit_id"] = "Permanent_Noise"
                print(f"[{i+1}] Confirmed Noise.")
                
            updated_metadatas.append(metadatas[i])
        except Exception:
            updated_metadatas.append(metadatas[i])

    # 2. Update the collection in bulk
    collection.update(ids=ids, metadatas=updated_metadatas)
    print("\n--- Rescue Complete ---")

if __name__ == "__main__":
    rescue_noise()
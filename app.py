#this is first phase code for simple chunking 
import os 
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
#new headers for the phase 2 where i will be doing semantic chunking
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings
#this is first phase code
def ingest_document(file_path: str):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Error: The target file does not exist '{file_path}'")
    print(f"[Phase 1] Target registered:{file_path}. Initiating stream parser.....:)")
    loader=PyPDFLoader(file_path)
    raw_pages=loader.load()
    print(f"[Phase 1]:success. Extracted {len(raw_pages)}pages.")
    return raw_pages
#phase 2 needed update for performing the semantic chunking 
def apply_smart_chunking(raw_documents):
   print("\n[Phase 2 ] intializing semantic embedding model for layout analysis....")
   embedding_engine = OpenAIEmbeddings(model="text-embedding-3-small")
   print("[phase 2 ] configuring semantic chunker with statistical percentile threshold.....")
   smart_splitter= SemanticChunker(
      embeddings=embedding_engine,
      breakpoint_threshold_type="percentile"
   )
   print(f"[phase 2] Analyzing the semantic boundaries and slicing documents......")
   semantic_chunks=smart_splitter.split_documents(raw_documents)
   print("[phase2] success! fragemnted {len(raw_documents)} pages into{len(semantic_chunks)} smart chunks.")
   return semantic_chunks
if __name__ == "__main__":
  load_dotenv()
  pages = ingest_document("sample.pdf")
  chunks = apply_smart_chunking(pages)
  if chunks:
     print("\n---[Inspection] first  smart chunk preview -----")
     print(chunks[0].page_content[:600])
     print("----------------------------------------")


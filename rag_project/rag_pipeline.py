import fitz
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
from nltk.tokenize import sent_tokenize
# import anthropic
from openai import OpenAI
import voyageai
import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
import os
import time

load_dotenv()
BATCH_SIZE=5
DELAY_SECONDS=21
voyage_api_key = os.getenv("VOYAGE_API_KEY")
anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")
openrouter_api_key = os.getenv("OPENROUTER_API_KEY")

llm_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=openrouter_api_key,
)
vo_client = voyageai.Client(api_key=voyage_api_key)

voyage_ef = embedding_functions.VoyageAIEmbeddingFunction(
    api_key=voyage_api_key,
    model_name="voyage-3-large"
)

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection("attention_paper", embedding_function=voyage_ef)

def ingress(path : str) -> str:
    doc = fitz.open(path)
    return "\n".join([page.get_text() for page in doc])

raw_text = ingress("NIPS-2017-attention-is-all-you-need-Paper.pdf")
    
def chunk_sentence(text : str, max_token : int = 600, overlap_sentences = 2):
    sentences = sent_tokenize(text)
    chunks, current, current_len = [], [], 0
    
    for sentence in sentences:
        token_count = len(sentence.split())
        if current_len + token_count > max_token and current:
            chunks.append(" ".join(current))
            current = current[-overlap_sentences:]
            current_len = sum(len(s.split()) for s in current)
        current.append(sentence)
        current_len += token_count
        
    if current:
        chunks.append(" ".join(current))
    return chunks


chunks = chunk_sentence(raw_text)
print(f"Total chunks to embed: {len(chunks)}")

#This is needed to bypass Voyager's rate limit.
for i in range(0, len(chunks), BATCH_SIZE):
    batch_chunks = chunks[i:i + BATCH_SIZE]
    batch_ids = [f'chunk_{j}' for j in range(i, i + len(batch_chunks))]
    
    print(f"Embedding batch {i // BATCH_SIZE + 1} of {len(chunks) // BATCH_SIZE + 1}")
    
    collection.add(
        documents=batch_chunks,
        ids=batch_ids
    )
    
    if i + BATCH_SIZE < len(chunks):
        print(f"Waiting for {DELAY_SECONDS} seconds before next batch...")
        time.sleep(DELAY_SECONDS)
        
print("All chunks have been embedded and added to the collection.")


def retrieve(query : str, top_k: int = 3):
    results = collection.query(
        query_texts = [query],
        n_results = top_k
    )
    return "\n\n".join(results['documents'][0])

def generate(query : str, context: str):
    prompt = f"Context: {context}\n\nQuestion: {query}\n\nAnswer:"
    response = llm_client.chat.completions.create(
        model="openai/gpt-oss-20b:free",
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content
    
query = "What is the key mechanism introduced in the paper?"
context = retrieve(query, top_k=3)
answer = generate(query, context)
print(f"OpenAI's Answer:\n{answer}")
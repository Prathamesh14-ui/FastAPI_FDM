# =========================
# STEP 0: INSTALL PACKAGES
# =========================
# Run this in terminal:
# pip install fastapi uvicorn python-multipart sqlalchemy passlib[bcrypt] python-jose sentence-transformers faiss-cpu PyMuPDF

# =========================
# STEP 1: MAIN APP
# =========================
from fastapi import FastAPI, UploadFile, File, Depends, HTTPException
from fastapi.security import OAuth2PasswordBearer
from jose import jwt
from passlib.context import CryptContext
import os

app = FastAPI()

# =========================
# STEP 2: SIMPLE AUTH (JWT)
# =========================
SECRET_KEY = "secret"
ALGORITHM = "HS256"

pwd_context = CryptContext(schemes=["pbkdf2_sha256"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="login")

fake_users_db = {}


def hash_password(password):
    return pwd_context.hash(password)


def verify_password(password, hashed):
    return pwd_context.verify(password, hashed)


def create_token(data: dict):
    return jwt.encode(data, SECRET_KEY, algorithm=ALGORITHM)


@app.post("/auth/register")
def register(username: str, password: str):
    if username in fake_users_db:
        raise HTTPException(status_code=400, detail="User exists")
    fake_users_db[username] = hash_password(password)
    return {"msg": "User created"}


@app.post("/auth/login")
def login(username: str, password: str):
    if username not in fake_users_db:
        raise HTTPException(status_code=400, detail="User not found")

    if not verify_password(password, fake_users_db[username]):
        raise HTTPException(status_code=400, detail="Wrong password")

    token = create_token({"sub": username})
    return {"access_token": token}


# =========================
# STEP 3: DOCUMENT UPLOAD
# =========================
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

documents_db = {}


@app.post("/documents/upload")
def upload_document(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_FOLDER, file.filename)

    with open(file_path, "wb") as f:
        f.write(file.file.read())

    documents_db[file.filename] = file_path

    return {"msg": "File uploaded", "file": file.filename}


@app.get("/documents")
def get_documents():
    return documents_db


# =========================
# STEP 4: RAG IMPLEMENTATION
# =========================
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import fitz  # PyMuPDF

model = SentenceTransformer('all-MiniLM-L6-v2')

index = faiss.IndexFlatL2(384)
chunks_store = []


def extract_text(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    return text


def chunk_text(text, size=200):
    words = text.split()
    return [" ".join(words[i:i+size]) for i in range(0, len(words), size)]


@app.post("/rag/index-document")
def index_document(filename: str):
    if filename not in documents_db:
        raise HTTPException(status_code=404, detail="File not found")

    text = extract_text(documents_db[filename])
    chunks = chunk_text(text)

    embeddings = model.encode(chunks)

    index.add(np.array(embeddings))
    chunks_store.extend(chunks)

    return {"msg": "Document indexed"}


@app.post("/rag/search")
def search(query: str):
    query_embedding = model.encode([query])

    D, I = index.search(np.array(query_embedding), k=5)

    results = [chunks_store[i] for i in I[0]]

    return {"results": results}


# =========================
# RUN APP
# =========================
# Run this in terminal:
# uvicorn main:app --reload

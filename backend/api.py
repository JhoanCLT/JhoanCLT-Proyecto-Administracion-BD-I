import psycopg2
from sentence_transformers import SentenceTransformer
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

class SearchQuery(BaseModel):
    query: str
    top_k: int = 3 

class SearchResult(BaseModel):
    contenido: str
    similaridad: float

print("Cargando modelo de IA en la API...")
model = SentenceTransformer('all-MiniLM-L6-v2')
print("Modelo cargado.")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def get_db_connection():
    conn = psycopg2.connect(
        dbname="proyecto_adb", user="postgres", password="1234",
        host="localhost", port="5555"
    )
    return conn

@app.post("/search", response_model=list[SearchResult])
def search(query: SearchQuery):
    """
    Recibe una consulta, la convierte en un vector y busca en la base de datos
    los documentos más similares.
    """
    print(f"Recibida consulta: '{query.query}'")
    
    pregunta_embedding = model.encode(query.query)
    
    conn = get_db_connection()
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT contenido, 1 - (embedding <=> %s::vector) AS similaridad
            FROM documentos
            ORDER BY similaridad DESC
            LIMIT %s;
            """,
            (pregunta_embedding.tolist(), query.top_k)
        )
        resultados = cur.fetchall()
    conn.close()
    
    response_data = [
        SearchResult(contenido=row[0], similaridad=row[1]) for row in resultados
    ]
    
    return response_data

# uvicorn api:app --reload
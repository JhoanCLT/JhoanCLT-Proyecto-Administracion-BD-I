import os
import psycopg2
from sentence_transformers import SentenceTransformer
import fitz

DB_NAME = "proyecto_adb"
DB_USER = "postgres"
DB_PASS = "1234"
DB_HOST = "localhost"
DB_PORT = "5555"
DOCS_FOLDER = '../procesar'

def conectar_db():
    """Establece conexión con la base de datos."""
    try:
        conn = psycopg2.connect(
            dbname=DB_NAME, user=DB_USER, password=DB_PASS, host=DB_HOST, port=DB_PORT
        )
        print("Conexión a la base de datos exitosa.")
        return conn
    except Exception as e:
        print(f"Error al conectar a la base de datos: {e}")
        return None

def limpiar_base_de_datos(conn):
    """Elimina todos los registros de la tabla de documentos."""
    with conn.cursor() as cur:
        cur.execute("TRUNCATE TABLE documentos RESTART IDENTITY;")
        conn.commit()
    print("Base de datos limpiada.")

def procesar_archivos():
    """Lee archivos de una carpeta, genera embeddings y los guarda en la BD."""
    conn = conectar_db()
    if not conn:
        return

    respuesta = input("¿Deseas limpiar la base de datos antes de la ingesta? (s/n): ")
    if respuesta.lower() == 's':
        limpiar_base_de_datos(conn)

    print("Cargando modelo de IA (la primera vez puede tardar)...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    print("Modelo cargado.")

    with conn.cursor() as cur:
        for filename in os.listdir(DOCS_FOLDER):
            filepath = os.path.join(DOCS_FOLDER, filename)
            contenido = ""
            
            print(f"\nProcesando archivo: {filename}")
            
            try:
                if filename.endswith(".txt"):
                    with open(filepath, 'r', encoding='utf-8') as f:
                        contenido = f.read()
                elif filename.endswith(".pdf"):
                    with fitz.open(filepath) as doc:
                        contenido = "".join(page.get_text() for page in doc)
                else:
                    print(f"   -> Archivo no soportado: {filename}")
                    continue

                if contenido.strip():
                    embedding = model.encode(contenido)
                    cur.execute(
                        "INSERT INTO documentos (contenido, metadata, embedding) VALUES (%s, %s, %s)",
                        (contenido, f'{{"fuente": "{filename}"}}', embedding.tolist())
                    )
                    print(f"   -> Documento '{filename}' procesado y almacenado.")
                else:
                    print(f"   -> Archivo '{filename}' está vacío o no contiene texto.")

            except Exception as e:
                print(f"   -> Error procesando '{filename}': {e}")

    conn.commit()
    conn.close()
    print("\nProceso de ingesta completado.")

if __name__ == "__main__":
    procesar_archivos()
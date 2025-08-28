import chromadb
import redis

client = chromadb.PersistentClient(path='./data/vector_db')
print("ChromaDB Setup Successfully. :)")


try:
    r = redis.Redis(host="localhost", port=6379, db=0)
    r.ping()
    print("Redis Connection Successfully. :)")
except Exception as e:
    print(f"Redis Not Available {e}")
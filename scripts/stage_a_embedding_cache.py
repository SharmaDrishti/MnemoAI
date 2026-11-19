"""Optional preprocessing cache; it stores hashes and vectors, never source text."""
import hashlib
import sqlite3
import numpy as np
from chunking_study import chunks
from mnemoai.embeddings import MODEL_REVISION

class EmbeddingCache:
    def __init__(self, path, model):
        self.model = model
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute('CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, value BLOB NOT NULL)')
        self.width = model.model.get_sentence_embedding_dimension()
        self.namespace = f'{MODEL_REVISION}|token-windows-v1|{model.model.max_seq_length}|f32|{self.width}|'

    def _key(self, payload):
        return hashlib.sha256((self.namespace + payload).encode('utf-8')).hexdigest()

    def prepare(self, payloads):
        unique = list(dict.fromkeys(payloads))
        result = {}
        missing = []
        for payload in unique:
            key = self._key(payload)
            row = self.db.execute('SELECT value FROM vectors WHERE key=?', (key,)).fetchone()
            if row is None:
                missing.append((payload, key))
            else:
                result[payload] = np.frombuffer(row[0], dtype='<f4').reshape(-1, self.width).tolist()
        flat, sizes = [], []
        for payload, _ in missing:
            pieces = chunks(payload, self.model.model.tokenizer, self.model.model.max_seq_length)
            flat.extend(pieces)
            sizes.append(len(pieces))
        encoded = []
        for start in range(0, len(flat), 32):
            batch = self.model.model.encode(flat[start:start+32], batch_size=32,
                                            convert_to_numpy=True, show_progress_bar=False)
            encoded.extend(batch.tolist())
            if start % 320 == 0:
                print('encoded cache misses', min(start + 32, len(flat)), '/', len(flat), flush=True)
        offset = 0
        with self.db:
            for (payload, key), count in zip(missing, sizes):
                vectors = encoded[offset:offset+count]
                offset += count
                result[payload] = vectors
                self.db.execute('INSERT OR IGNORE INTO vectors VALUES (?,?)',
                                (key, np.asarray(vectors, dtype='<f4').tobytes()))
        total_chunks = sum(len(value) for value in result.values())
        return result, total_chunks, {'hits':len(unique)-len(missing),'misses':len(missing),
                                     'cache_file_bytes':self.path.stat().st_size}

    def close(self):
        self.db.close()


"""SQLite for development, Qdrant for persistent isolated uploads; demo is read-only."""

import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path

import httpx
import numpy as np

from .documents import Chunk
from .embeddings import UpstreamError


class SQLiteStore:

    def __init__(self, s):
        self.s = s
        self.path = Path(s.db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        with self.connect() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS chunks("
                "scope TEXT, provider TEXT, id TEXT, "
                "doc_id TEXT, payload TEXT, vector TEXT, "
                "PRIMARY KEY(scope,provider,id))"
            )

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)

        try:
            with db:
                yield db
        finally:
            db.close()

    def load(self, scope, doc_id=None):
        sql = "SELECT payload,vector FROM chunks WHERE scope=? AND provider=?"

        args = [scope, self.s.embed_provider]

        if doc_id:
            sql += " AND doc_id=?"
            args.append(doc_id)

        with self.connect() as db:
            records = db.execute(sql + " ORDER BY id", args).fetchall()

        return [
            (
                Chunk(**json.loads(p)),
                np.asarray(json.loads(v), dtype=np.float32)
            )
            for p, v in records
        ]

    def put(self, scope, chunks, vectors):
        with self.connect() as db:
            db.executemany(
                "INSERT OR REPLACE INTO chunks VALUES (?,?,?,?,?,?)",
                [
                    (
                        scope,
                        self.s.embed_provider,
                        c.id,
                        c.doc_id,
                        json.dumps(c.record(), ensure_ascii=False),
                        json.dumps(v.tolist())
                    )
                    for c, v in zip(chunks, vectors)
                ]
            )

    def delete(self, scope, doc_id=None):
        sql = "DELETE FROM chunks WHERE scope=? AND provider=?"

        args = [scope, self.s.embed_provider]

        if doc_id:
            sql += " AND doc_id=?"
            args.append(doc_id)

        with self.connect() as db:
            db.execute(sql, args)


class QdrantStore:

    def __init__(self, s, corpus):
        self.s = s
        self.corpus = corpus

        self.base = s.qdrant_url.rstrip("/") + "/collections/"

        self.headers = {
            "api-key": s.qdrant_key
        }

        self.private_ready = False
        self.demo_ready = False

        self.lock = threading.Lock()

    def call(
        self,
        method,
        collection,
        path="",
        body=None,
        missing_ok=False
    ):
        try:
            res = httpx.request(
                method,
                self.base + collection + path,
                headers=self.headers,
                json=body,
                timeout=60
            )

            if missing_ok and res.status_code == 404:
                return None

            if not res.is_success:
                raise UpstreamError(
                    f"Qdrant HTTP {res.status_code}. "
                    "Check endpoint, key and collection."
                )

            return res.json()["result"]

        except (httpx.HTTPError, KeyError, ValueError):
            raise UpstreamError(
                "Qdrant connection/response failed."
            ) from None

    def check_schema(self, info):
        config = (
            info.get("config", {})
            .get("params", {})
            .get("vectors", {})
        )

        if (
            config.get("size") != 384
            or str(config.get("distance", "")).lower() != "cosine"
        ):
            raise UpstreamError(
                "Qdrant collection must use "
                "384-dimensional Cosine vectors."
            )

    def ensure_demo(self):
        with self.lock:

            if self.demo_ready:
                return

            info = self.call(
                "GET",
                self.s.demo_collection,
                missing_ok=True
            )

            if info is None:
                raise UpstreamError(
                    "Existing Colab demo collection not found. "
                    "Verify QDRANT_DEMO_COLLECTION."
                )

            self.check_schema(info)

            count = self.call(
                "POST",
                self.s.demo_collection,
                "/points/count",
                {"exact": True}
            )["count"]

            if count != len(self.corpus.chunks):
                raise UpstreamError(
                    "Demo collection point count differs "
                    "from bundled 65-point corpus."
                )

            self.demo_ready = True

    def ensure_private(self):
        with self.lock:

            if self.private_ready:
                return

            info = self.call(
                "GET",
                self.s.private_collection,
                missing_ok=True
            )

            # Create private collection if missing
            if info is None:

                try:
                    self.call(
                        "PUT",
                        self.s.private_collection,
                        body={
                            "vectors": {
                                "size": 384,
                                "distance": "Cosine"
                            }
                        }
                    )

                except UpstreamError:
                    if self.call(
                        "GET",
                        self.s.private_collection,
                        missing_ok=True
                    ) is None:
                        raise

                info = self.call(
                    "GET",
                    self.s.private_collection
                )

            # Validate E5 vector configuration
            self.check_schema(info)

            # FIX: Create required payload indexes
            # for Qdrant Cloud filtered search.
            payload_schema = info.get("payload_schema", {})

            for field in ("scope", "doc_id"):

                if field not in payload_schema:

                    self.call(
                        "PUT",
                        self.s.private_collection,
                        "/index?wait=true",
                        {
                            "field_name": field,
                            "field_schema": "keyword"
                        }
                    )

            self.private_ready = True

    @staticmethod
    def filt(scope, doc_id=None):

        match = [
            {
                "key": "scope",
                "match": {"value": scope}
            }
        ]

        if doc_id:

            match.append(
                {
                    "key": "doc_id",
                    "match": {"value": doc_id}
                }
            )

        return {"must": match}

    @staticmethod
    def private_chunk(point, scope):

        p = dict(point["payload"])

        if (
            p.pop("scope", None) != scope
            or p.get("kind") != "private"
        ):

            raise UpstreamError(
                "Private workspace filter mismatch."
            )

        return Chunk(**p)

    def load(self, scope, doc_id=None):

        self.ensure_private()

        rows = []
        offset = None

        while True:

            body = {
                "filter": self.filt(scope, doc_id),
                "limit": 100,
                "with_payload": True,
                "with_vector": False
            }

            if offset is not None:
                body["offset"] = offset

            result = self.call(
                "POST",
                self.s.private_collection,
                "/points/scroll",
                body
            )

            rows.extend(
                (self.private_chunk(p, scope), None)
                for p in result["points"]
            )

            offset = result.get("next_page_offset")

            if len(rows) > self.s.max_chunks:

                raise UpstreamError(
                    "Workspace index exceeds configured limit."
                )

            if offset is None:
                return rows

    def put(self, scope, chunks, vectors):

        self.ensure_private()

        points = [
            {
                "id": c.id,
                "vector": v.tolist(),
                "payload": dict(
                    c.record(),
                    scope=scope
                )
            }
            for c, v in zip(chunks, vectors)
        ]

        self.call(
            "PUT",
            self.s.private_collection,
            "/points?wait=true",
            {"points": points}
        )

    def delete(self, scope, doc_id=None):

        self.ensure_private()

        self.call(
            "POST",
            self.s.private_collection,
            "/points/delete?wait=true",
            {
                "filter": self.filt(scope, doc_id)
            }
        )

    def dense(
        self,
        scope,
        q,
        limit,
        include_demo=True,
        doc_id=None
    ):

        hits = []

        # Search public demo collection
        if include_demo and (
            doc_id is None
            or doc_id in self.corpus.by_doc
        ):

            self.ensure_demo()

            body = {
                "query": q.tolist(),
                "limit": limit,
                "score_threshold": self.s.threshold,
                "with_payload": True,
                "with_vector": False
            }

            if doc_id:

                body["filter"] = {
                    "must": [
                        {
                            "has_id": [
                                c.id
                                for c in self.corpus.chunks
                                if c.doc_id == doc_id
                            ]
                        }
                    ]
                }

            result = self.call(
                "POST",
                self.s.demo_collection,
                "/points/query",
                body
            )

            for p in result["points"]:

                c = self.corpus.by_id.get(str(p["id"]))

                # Use canonical bundled text,
                # not arbitrary remote content.
                if (
                    c is None
                    or (doc_id and c.doc_id != doc_id)
                ):

                    raise UpstreamError(
                        "Unexpected demo collection point."
                    )

                score = float(p["score"])

                if score > self.s.threshold:
                    hits.append((c, score))

        # Search isolated private collection
        if (
            doc_id is None
            or doc_id not in self.corpus.by_doc
        ):

            self.ensure_private()

            body = {
                "query": q.tolist(),
                "filter": self.filt(scope, doc_id),
                "limit": limit,
                "score_threshold": self.s.threshold,
                "with_payload": True,
                "with_vector": False
            }

            result = self.call(
                "POST",
                self.s.private_collection,
                "/points/query",
                body
            )

            hits.extend(
                (
                    self.private_chunk(p, scope),
                    float(p["score"])
                )
                for p in result["points"]
                if float(p["score"]) > self.s.threshold
            )

        return sorted(
            hits,
            key=lambda x: (-x[1], x[0].id)
        )[:limit]

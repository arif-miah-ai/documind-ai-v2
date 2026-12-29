
import io
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import httpx

from fastapi.testclient import TestClient
from documind.api import create_app
from documind.artifacts import DemoCorpus
from documind.documents import make_chunks, tokenize
from documind.embeddings import hash_embedding, UpstreamError
from documind.generation import generate
from documind.settings import Settings
from documind.storage import QdrantStore


class DocuMindTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

        self.settings = Settings(
            db_path=self.tmp.name + '/test.db',
            api_key='test-key'
        )

        self.app = create_app(self.settings)
        self.client = TestClient(self.app)

        self.headers = {
            'X-API-Key': 'test-key',
            'X-Workspace': 'a' * 64
        }

    def tearDown(self):
        self.client.close()
        self.tmp.cleanup()

    def get(self, path, headers=None):
        return self.client.get(
            path,
            headers=self.headers if headers is None else headers
        )

    def ask(self, question, **extra):
        return self.client.post(
            '/v1/ask',
            headers=self.headers,
            json=dict(question=question, **extra)
        )

    def upload(
        self,
        filename='private.txt',
        body=b'Zirconproject launch code is Avoquartz.'
    ):
        return self.client.post(
            '/v1/documents',
            headers=self.headers,
            files={'file': (filename, body)}
        )

    def test_artifacts(self):
        c = DemoCorpus(self.settings)

        self.assertEqual(
            (len(c.by_doc), len(c.chunks), c.vectors.shape),
            (20, 65, (65, 768))
        )

        self.assertTrue(
            np.array_equal(
                c.vectors,
                np.stack([
                    hash_embedding(x.text)
                    for x in c.chunks
                ])
            )
        )

        e = DemoCorpus(
            replace(self.settings, embed_provider='e5')
        )

        self.assertEqual(e.vectors.shape, (65, 384))

    def test_health(self):
        self.assertEqual(
            self.get('/health', {}).json()['demo_chunks'],
            65
        )

        self.assertEqual(
            self.get('/v1/diagnostics').json()['dimension'],
            768
        )

    def test_auth(self):
        self.assertEqual(
            self.get('/v1/documents', {}).status_code,
            401
        )

        self.assertEqual(
            self.get(
                '/v1/documents',
                {'X-API-Key': 'test-key'}
            ).status_code,
            400
        )

    def test_bm25(self):
        r = self.ask(
            'How many annual leave days do employees receive?',
            mode='bm25'
        )

        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()['status'], 'extractive')

        self.assertEqual(
            r.json()['sources'][0]['filename'],
            'hr_leave.txt'
        )

        self.assertIn(
            '20',
            r.json()['sources'][0]['text']
        )

    def test_bangla(self):
        self.assertIn(
            'কর্মীরা',
            tokenize('কর্মীরা বার্ষিক ছুটি পান।')
        )

        r = self.ask(
            'কর্মীদের বার্ষিক ছুটি কত দিন?',
            mode='bm25'
        ).json()

        self.assertTrue(
            any(
                s['filename'] == 'bn_hr.txt'
                for s in r['sources']
            )
        )

    def test_no_context(self):
        r = self.ask(
            'quuxzzjxplm',
            mode='bm25'
        ).json()

        self.assertEqual(
            r['status'],
            'insufficient_context'
        )

        self.assertEqual(r['sources'], [])

    def test_modes(self):
        for mode in ('dense', 'hybrid'):

            r = self.ask(
                'Annual leave employees',
                mode=mode
            )

            self.assertEqual(r.status_code, 200)
            self.assertGreater(r.json()['retrieved'], 0)

    def test_upload_isolation_delete(self):
        r = self.upload()

        self.assertEqual(r.status_code, 200)

        data = r.json()

        self.assertEqual(data['new_chunks'], 1)

        self.assertEqual(
            self.upload().json()['new_chunks'],
            0
        )

        result = self.ask(
            'Zirconproject launch code',
            mode='bm25',
            include_demo=False
        ).json()

        self.assertIn('Avoquartz', result['answer'])

        other = dict(
            self.headers,
            **{'X-Workspace': 'b' * 64}
        )

        self.assertEqual(
            len(
                self.get(
                    '/v1/documents',
                    other
                ).json()['documents']
            ),
            20
        )

        response = self.client.post(
            '/v1/ask',
            headers=other,
            json={
                'question': 'Zirconproject',
                'include_demo': False,
                'mode': 'bm25'
            }
        ).json()

        self.assertEqual(response['retrieved'], 0)

        self.client.delete(
            '/v1/documents/' + data['doc_id'],
            headers=other
        )

        self.assertEqual(
            len(self.get('/v1/documents').json()['documents']),
            21
        )

        self.client.delete(
            '/v1/documents/' + data['doc_id'],
            headers=self.headers
        )

        self.assertEqual(
            len(self.get('/v1/documents').json()['documents']),
            20
        )

    def test_demo_immutable(self):
        doc = self.get(
            '/v1/documents'
        ).json()['documents'][0]

        response = self.client.delete(
            '/v1/documents/' + doc['doc_id'],
            headers=self.headers
        )

        self.assertEqual(response.status_code, 400)

        self.assertEqual(
            self.client.delete(
                '/v1/documents',
                headers=self.headers
            ).status_code,
            200
        )

        self.assertEqual(
            len(self.get('/v1/documents').json()['documents']),
            20
        )

    def test_summary_and_validation(self):
        doc = self.get(
            '/v1/documents'
        ).json()['documents'][0]

        self.assertEqual(
            self.ask(
                'Summarize',
                task='summary',
                doc_id=doc['doc_id']
            ).status_code,
            200
        )

        self.assertEqual(
            self.ask(
                'Summarize',
                task='summary'
            ).status_code,
            400
        )

        self.assertEqual(
            self.ask('x', top_k=9).status_code,
            422
        )

        self.assertEqual(
            self.upload('test.exe').status_code,
            400
        )

        self.assertEqual(
            self.upload('empty.txt', b'').status_code,
            400
        )

    def test_file_formats(self):
        from docx import Document
        from pathlib import Path

        d = Document()
        d.add_paragraph('A sample paragraph')

        f = io.BytesIO()
        d.save(f)

        self.assertIn(
            'sample paragraph',
            make_chunks(
                'scope',
                'sample.docx',
                f.getvalue()
            )[0].text
        )

        self.assertIn(
            'item: notebook',
            make_chunks(
                'scope',
                'sample.csv',
                b'item,price\nnotebook,50'
            )[0].text
        )

        self.assertTrue(
            make_chunks(
                'scope',
                'sample.md',
                b'# Heading\n\nmarkdown text'
            )
        )

        pdf = next(Path('data').rglob('*.pdf'))

        self.assertTrue(
            make_chunks(
                'scope',
                pdf.name,
                pdf.read_bytes()
            )
        )

    def test_gemini_citations_mock(self):
        s = replace(
            self.settings,
            generation_provider='gemini',
            gemini_key='fake'
        )

        chunk = DemoCorpus(s).chunks[0]

        def response(txt):
            return httpx.Response(
                200,
                json={
                    'candidates': [
                        {
                            'content': {
                                'parts': [
                                    {'text': txt}
                                ]
                            }
                        }
                    ]
                }
            )

        with patch(
            'documind.generation.httpx.post',
            return_value=response('Answer [S1]')
        ) as call:

            a, src, status = generate(
                s,
                'question',
                [(chunk, .9)]
            )

            self.assertEqual(status, 'generated')
            self.assertEqual(src[0]['reference'], 'S1')

            self.assertEqual(
                call.call_args.kwargs['headers']['x-goog-api-key'],
                'fake'
            )

        with patch(
            'documind.generation.httpx.post',
            return_value=response('Answer [S9]')
        ):

            self.assertEqual(
                generate(
                    s,
                    'question',
                    [(chunk, .9)]
                )[2],
                'invalid_citations'
            )

        with patch(
            'documind.generation.httpx.post',
            return_value=httpx.Response(429)
        ):

            with self.assertRaises(UpstreamError):
                generate(
                    s,
                    'question',
                    [(chunk, .9)]
                )

        with patch(
            'documind.generation.httpx.post'
        ) as call:

            self.assertEqual(
                generate(s, 'question', [])[2],
                'insufficient_context'
            )

            call.assert_not_called()

    def test_qdrant_filter_mock(self):
        s = replace(
            self.settings,
            embed_provider='e5',
            vector_backend='qdrant',
            qdrant_url='https://example.invalid',
            qdrant_key='fake'
        )

        corpus = DemoCorpus(s)
        store = QdrantStore(s, corpus)
        c = corpus.chunks[0]

        schema = {
            'config': {
                'params': {
                    'vectors': {
                        'size': 384,
                        'distance': 'Cosine'
                    }
                }
            },
            'payload_schema': {}
        }

        calls = []

        def call(
            method,
            collection,
            path='',
            body=None,
            missing_ok=False
        ):

            calls.append(
                (method, collection, path, body)
            )

            if method == 'GET':
                return schema

            if path == '/points/count':
                return {'count': 65}

            # Mock payload index creation
            if method == 'PUT' and path == '/index?wait=true':

                self.assertEqual(
                    collection,
                    s.private_collection
                )

                self.assertIn(
                    body['field_name'],
                    ('scope', 'doc_id')
                )

                self.assertEqual(
                    body['field_schema'],
                    'keyword'
                )

                return {'status': 'completed'}

            if path == '/points/query':

                if collection == s.demo_collection:
                    return {
                        'points': [
                            {
                                'id': c.id,
                                'score': .92
                            }
                        ]
                    }

                self.assertEqual(
                    collection,
                    s.private_collection
                )

                self.assertEqual(
                    body['filter']['must'][0],
                    {
                        'key': 'scope',
                        'match': {'value': 'workspace'}
                    }
                )

                return {'points': []}

            self.fail('Unexpected Qdrant call')

        with patch.object(
            store,
            'call',
            side_effect=call
        ):

            result = store.dense(
                'workspace',
                corpus.vectors[0],
                4
            )

            self.assertGreater(len(result), 0)
            self.assertEqual(result[0][0].id, c.id)

        # Validate both required payload indexes
        index_fields = [
            body['field_name']
            for method, collection, path, body in calls
            if method == 'PUT'
            and collection == s.private_collection
            and path == '/index?wait=true'
        ]

        self.assertCountEqual(
            index_fields,
            ['scope', 'doc_id']
        )

        # Ensure demo collection remains immutable
        self.assertFalse(
            any(
                method in ('PUT', 'DELETE')
                and collection == s.demo_collection
                for method, collection, _, _ in calls
            )
        )

    def test_rate_limit(self):
        with TestClient(
            create_app(
                replace(
                    self.settings,
                    request_limit=1
                )
            )
        ) as c:

            self.assertEqual(
                c.get(
                    '/v1/documents',
                    headers=self.headers
                ).status_code,
                200
            )

            self.assertEqual(
                c.get(
                    '/v1/documents',
                    headers=self.headers
                ).status_code,
                429
            )


if __name__ == '__main__':
    unittest.main()

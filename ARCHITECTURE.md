# C-06 / C-09
Run service:app for M01/M02/M04 and the single Q3 consumer worker.consume.
PR 2 provides protected spans. compression.py owns the live M02 adapter and rejects invalid output.
PR 3/4 provide search_chunks and the shared E5 loader. Use pipeline.py, store.py, worker.py
for owner checks, versioned revocations and 384/64 token windows.
The alternative src/ml_rag/api.py and consumer use different lifecycle semantics and are not started.
Never start two consumers against Q3. The live schema uses root 03_ml.sql and 04_revocations.sql.
The sql/ scripts and TEST_DATABASE_URL are for disposable PR tests only.
C-09 uses llm.py and llama-server. C-05 is a sibling checkout from https://github.com/aigate-platform/ocr-service .
See the local stack README for ports and test setup.

# Model providers and data boundaries

`--mode demo` is an extractive CPU baseline. `--mode local` requires an already-running OpenAI-compatible server bound to loopback and an installed model. `--mode online` asks explicitly for permission to send the retrieved passages to the chosen HTTPS endpoint. Modes never silently switch.

```console
python -m evidence_rag ask --query "What does it say?" --mode local --base-url http://127.0.0.1:11434/v1 --model LOCAL_MODEL
python -m evidence_rag ask --query "What does it say?" --mode online --base-url HTTPS_PROVIDER_V1_BASE --model HOSTED_MODEL --token-env RAG_API_TOKEN --enable-online
```

For hosted mode, set `RAG_API_TOKEN` in your OS credential/environment setup. Never put a token in command arguments, code, workspace files or examples. Use an endpoint that implements `chat/completions`, including a provider's compatibility route when it offers one. No live hosted provider is part of the test suite. The connector rejects redirects and doesn't pass retrieved excerpts through a proxy set in the shell.

Install optional model adapters with `python -m pip install ".[models]"`. Download your chosen, licensed embeddings and cross-encoder into local directories separately, pin their model versions, then use `--embedding-model-dir` and `--reranker-model-dir`. The adapters are local-files-only. Local mode still depends on the separate inference server's own behavior; confirm that server isn't set to forward prompts to a hosted model.

Outputs may contain your document excerpts. Keep your input folders, workspace, output JSON and opted-in local history outside the repository. Export deliberately. Validating a citation ID and an exact source quote does not automatically validate every generated claim; read the source next to the answer. Scanned image-only PDFs need OCR before import. Complex RTL PDF extraction may need corpus-specific review.

## Recorded local generation smoke test

An actual loopback request reached Qwen2.5-0.5B-Instruct (revision `7ae557604adf67be50417f59c2c2f167def9a775`) on CPU using installed weights and an OpenAI-compatible test server. The model returned an answer without a citation on the sample flood question. The client rejected it and abstained. This verifies the local transport and failure handling, not an end-to-end quality pass for that model. The README demo therefore stays extractive by default. The hosted adapter has a mocked transport test and was not run against a live service.

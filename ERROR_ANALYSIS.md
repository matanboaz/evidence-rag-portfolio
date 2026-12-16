# Error analysis: diagnose the stage before changing the model

Log a query's language, expected evidence, answerability, retrieval method and rank, the answer state, and what would reproduce the problem. Assign the earliest failing stage as the primary label; use secondary labels if later stages also fail. For held-out data, never change the expected evidence after looking at the model's answer. Keep user documents and raw prompts out of shared evaluation logs.

| Category | How to tell | Reasonable next check |
|---|---|---|
| Source loss at ingestion | The approved page contains the evidence, but the extracted text or generated chunks don't. | Inspect the PDF text/RTL order, approved boundaries, and chunk edges before changing search. |
| Wrong or missing evidence at retrieval | The expected chunk exists, but no relevant passage makes the top k. | Compare exact terms, alternate spellings, dense retrieval, candidate-pool sizes and language coverage. |
| Relevant candidate ranked too low | A matching passage is in the candidate pool but falls below the cutoff. | Compare rankings before/after fusion or reranking, keeping the candidate pool fixed. |
| Retrieved evidence ignored or misread | The model received sufficient passages, but the answer contradicts, omits or overstates them. | Verify the generation input and extract the unsupported claim; this is not retrieval recall. |
| Citation mismatch | A citation is missing, fabricated, points to the wrong page, or quotes real text that doesn't support the claim. | Separate citation integrity from semantic support. An exact quote from the right chunk still might not support the answer. |
| No answer in the corpus, or not enough from both sides | The reference says the question is unanswerable, or the comparison lacks one side's evidence. | Correct outcome is abstention; if it answers, report a false-positive answer rather than a retrieval recall error. |
| Provider/output failure | Timeout, missing credentials or malformed output prevents a result. | Diagnose the adapter separately. Don't score this as a search relevance failure. |

## Examples from the keyless run

- **Cross-language retrieval miss:** the English tree-species query did not surface its labeled Hebrew passage in the top three. The same corpus answers both languages independently. This says nothing positive about cross-language transfer for the hashed character baseline: it has no semantic translation capacity.
- **Unsupported Hebrew query false positive:** the question about a museum ceiling has no answer in the corpus, yet the keyless mode can still emit an excerpt. This is an abstention false positive, even if the displayed quote is real. Next: calibrate evidence thresholds on separate examples and try a multilingual semantic retriever. Do not adjust a cutoff on this one probe and report it as a held-out success.
- **Model omitted citations:** one live loopback smoke test used Qwen2.5-0.5B-Instruct and passed it a relevant passage. It returned an answer with no citation. The application rejected the answer and abstained; this was an output/citation failure, not a retrieval miss. It is one example, not a claim about that model in general.

In the neural run, dense retrieval put the cross-language English-to-Hebrew target first. Fusion with lexical results pushed it below the top three and the cross-encoder restored it to rank two. This is a ranking error after successful candidate generation, not an ingestion error. Dense alone was best for that example.

Full rows and failed query examples: [demo/benchmark-keyless.json](demo/benchmark-keyless.json). This fixture is an illustrative smoke check, not a real-world benchmark.

[Recorded offline neural run](demo/benchmark-neural.json) includes the pinned model revisions and per-query failures.

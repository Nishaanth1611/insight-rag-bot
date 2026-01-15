## `report.md`

```md
## Architecture
This system uses Retrieval-Augmented Generation (RAG) combining FAISS vector search with a locally hosted LLaMA model.

## Challenges
- Preventing hallucinations
- Chunk relevance
- Prompt tuning

## Solutions
- Strict context-only prompt
- Low temperature
- Top-K retrieval

## Evaluation
- Accurate for in-scope questions
- Safely declines out-of-scope queries

## Future Improvements
- Conversation memory
- Streaming responses
- UI integration
- PGVector for production
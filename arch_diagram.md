# Sparse Reasoning Engine (LangSRE) Architecture Diagram

---

```
╔══════════════════════════════════════════════════════════════════╗
║                     SPARSE REASONING ENGINE                      ║
║                     (SRE GENERATION LOOP)                        ║
╚══════════════════════════════════════════════════════════════════╝

                          ┌─────────────────┐
                          │   User Prompt   │
                          └────────┬────────┘
                                   │
                                   ▼
                    ┌─────────────────────────┐
                    │         Encoder         │
                    │  (BPE + Local Attention)│
                    └────────┬────────────────┘
                             │
                             ▼
                 ┌──────────────────────────────┐
                 │           Router             │
                 │   (Intent + Task Detection)  │
                 └────────┬─────────────────────┘
                          │
          ┌───────────────┼────────────────────────┐
          │               │                        │
          ▼               ▼                        ▼
┌────────────────┐ ┌────────────────┐   ┌─────────────────────┐
│  Expert Critic │ │  Expert Critic │   |  Reasoning Critic   │
│   (Correctness)│ │   (Structure)  │   │ (Global Evaluation) │
└───────┬────────┘ └───────┬────────┘   └──────────┬──────────┘
        │                  │                       │
        └──────────┬───────┴──────────────┬────────┘
                   │  Constraint Signals  │
                   ▼                      ▼
        ┌───────────────────────────────────────────┐
        │               Constraint Pack             │
        │  • Required elements                      │
        │  • Forbidden patterns                     │
        │  • Confidence targets                     │
        └───────────────┬───────────────────────────┘
                        │
                        ▼
              ┌──────────────────────────┐
              │        LangNodes         │
              │  (Token Generation Only) │
              └────────────┬─────────────┘
                           │
                           ▼
                ┌────────────────────────┐
                │      Draft Output      │
                └────────────┬───────────┘
                             │
                             ▼
              ┌──────────────────────────┐
              │     Reasoning Node       │
              │  (Scores Structure Only) │
              └────────────┬─────────────┘
                           │
              ┌────────────┴─────────────┐
              │                          │
              ▼                          ▼
      ┌───────────────┐        ┌─────────────────┐
      │   STOP (OK)   │        │ REFINE REQUIRED │
      └───────┬───────┘        └────────┬────────┘
              │                         │
              ▼                         │
     ┌─────────────────┐                │
     │     Decoder     │◄───────────────┘
     │ (Formatting &   │
     │  Validation)    │
     └────────┬────────┘
              │
              ▼
       ┌───────────────┐
       │ Final Output  │
       └───────────────┘
```

## Design Notes

- Experts NEVER generate text
- LangNodes never judge correctness
- Reasoning Node judges structure, Not fluency
- Refinement loop is bounded and explicit
- Decoder guarantees valid termination
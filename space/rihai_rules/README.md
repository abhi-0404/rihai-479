# rihai_rules

The rule engine and offence tables of Rihai-479, copied from the project repository
(https://github.com/abhi-0404/rihai-479) so that the decision step runs
without it. Dataset: https://huggingface.co/datasets/abhi-0404/rihaibench-479

Use: `sys.path.insert(0, "rihai_rules")`, then `import rihai.eval.pipeline`. Needs `pydantic`,
`python-dateutil` and `pyyaml`, no GPU. `plain_language.py` turns a verdict into plain sentences.

Files copied from the repository (unchanged): schema.py, rules/ (Section 479 BNSS engine and its
config), tables/ (BNS and IPC offence tables with maximum punishments), gen/prompt.py (the fixed
model prompt), eval/parse.py (JSON extraction), eval/pipeline.py (model facts to engine verdict),
eval/grounding.py and verify/extract.py (imported by the pipeline; grounding is off by default).
Legal reading of each rule: docs/RULES_SPEC.md in the repository. Screening aid, not legal advice.

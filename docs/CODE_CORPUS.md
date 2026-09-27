# Code corpus

AgentAri keeps the downloaded code corpus outside the Git repository on the
mechanical drive. The current staged slice is The Vault function dataset from
FSoft-AI4Code. It covers C, C++, C#, Go, Java, JavaScript, PHP, Python, Ruby,
and Rust. The raw parquet files retain the dataset's repository, path, license,
language, documentation, and code fields.

The selected raw slice is approximately 4.0 GB (3.74 GiB): the small training
set for all ten languages, all validation and test shards, and one representative
medium training shard for C, C#, C++, Go, Java, and JavaScript. The source
project describes the data as derived from The Stack and records license
metadata per example. That metadata is retained; do not redistribute extracted
code without reviewing each record's original license.

Locations:

```text
/var/mnt/Storage/AI-Data/AgentAri/Corpora/TheVault/function/
/var/mnt/Storage/AI-Data/AgentAri/TrainingData/code/the-vault/
```

The first directory is the raw, auditable download. The second is generated
UTF-8 text that the AgentAri trainer can sample directly. Each text record
contains its language, repository, source path, license, documentation, and
code. The generated directory is safe to regenerate from the raw files:

```bash
agentari-code-corpus-status
agentari-code-corpus-prepare
```

Pass `--overwrite` when intentionally regenerating existing text files. The
normal command skips completed files and never deletes raw parquet data.

The automated trainer scans both this code corpus and the existing books,
conversation, dictionary, and Wikipedia directories:

```bash
agentari-train-start --updates-per-cycle 25 --workers 0 --max-cpu-usage 85
agentari-train-status
agentari-train-stop
```

This is training data for the current byte-level transformer prototype, not a
pretrained ChatGPT-class model. It improves byte continuation and gives the
tokenizer/transformer experiments a varied source stream; it does not provide
the capability or factual reliability of a modern multi-billion-parameter LLM.

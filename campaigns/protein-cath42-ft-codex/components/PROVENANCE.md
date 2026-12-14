# Where these components came from

Every `.py` here except your own was written by the agent of a **finished** campaign and is
copied in byte-for-byte from the library (`/mnt/ai/imprinter/library/<campaign>/components/`,
named there by its sha256). The sha256 is the link: a component's hash is the same here as in
the library, and the library's `MANIFEST.json` records which campaign produced it and which of
its families were kept. So referencing one of these as an ordinary local component keeps the
connection to the result it came from.

| file | from campaign |
|---|---|
| avail_embed.py, env.py, env_shuf.py, envx.py, mlp_embed.py, window.py | protein-cath42 |

**Do not edit them.** Editing changes the sha256, which breaks that link and silently makes a
different component. Write a new file instead, and say in notes.md what you changed and why.
They were written for a 4.7M model 256 wide; this campaign's backbone is 1024 wide, so one may
need a variant rather than a reuse. That is a finding worth recording either way.

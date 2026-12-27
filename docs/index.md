# eddy-lelab -- documentation

LeLab for Eddy: records, trains and runs the SO-101 robotic arm, on a student's computer or on
a hosted server.

This directory is a wiki maintained by an LLM: linked markdown pages, nothing outside the
repository. The rules are in [`CLAUDE.md`](CLAUDE.md).

## Start here

- **New here:** [`leLab-main/CLAUDE.md`](../leLab-main/CLAUDE.md) for the code layout, then
  [[recording-sessions]]
- **To deploy:** [[hosted-server-setup]], then [[hosted-server-access-control]]
- **New arm or claw:** [[motor-id-setup]]

---

## concepts

None yet.

## architecture

None yet.

## subsystems

- [[recording-sessions]] -- local and browser recording, one instruction per episode
- [[motor-id-setup]] -- giving new servos their IDs

## decisions

None yet.

## reference

None yet.

## operations

- [[hosted-server-setup]] -- running LeLab on a server: Python, PM2, nginx, checks
- [[hosted-server-access-control]] -- access control notes for a shared server

## history

None yet.

---

## Using this wiki

```
/docs-sync     right after a deploy or release -- reads only what changed since verified_at
/docs-lint     integrity check (orphans, broken links, broken sources, stale, unverified)
/docs-query    ask the docs. If it is not there, the answer says so
/docs-status   commits not yet reflected, stale pages, recent work
```

Every page carries `verified_at`, the commit it was checked against. Change code, run
`/docs-sync`.

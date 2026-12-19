# prima

An agent harness in a terminal UI, after [Freehand](https://github.com/microsoft/FreeHand)
([arXiv 2612.02442](https://arxiv.org/abs/2612.02442)): the model gets a short descriptive prompt, one `bash` tool
whose timeout it sets, its own conversation as an editable file, and a meter of what it has spent. Everything else
is the model's to decide. It works with Claude, GPT and Gemini.

Freehand leaves the boundary to you ("use a container"). prima adds one, in the shape of Claude Code's auto mode:

- **Every command runs in a sandbox** (Seatbelt on macOS, bubblewrap on Linux): no network, writes only to the
  working directory, temporary directories and the session's context directory. The credential directories listed
  in `deny_read`, prima's own state and its API keys cannot be read, and a sandboxed command cannot ask another
  program to run something for it (LaunchServices and Apple Events on macOS; the D-Bus session bus, systemd,
  Docker, X11 and the ssh agent on Linux).
- **A command that asks to leave the sandbox** (`escalate: true`) is reviewed before it runs: by a separate
  classifier model in `auto` mode, by you in `ask` mode. A refusal goes back to the model with its reason.
- **The reviewer reads a ledger the harness owns**, not the transcript: your messages and the commands run so far.
  The model can rewrite its transcript, so nothing it writes there (or reads from a hostile file) reaches the
  reviewer. Command output is never shown to it.

## Use

```sh
cargo build --release
target/release/prima login                 # an Anthropic key; or: login openai, login gemini
target/release/prima                       # interactive, in the current directory
target/release/prima --model gpt-6.2-astra # the provider follows the model's name
target/release/prima --provider gemini     # or name it: anthropic, openai, gemini, openai-chat
target/release/prima -c                    # continue the last session here (with its provider)
target/release/prima -p "fix the failing test"   # headless: activity on stderr, reply on stdout
target/release/prima -p "..." --json --max-cost 2
target/release/prima --mode ask            # ask you instead of the classifier
target/release/prima config                # where things are, and the settings in effect
```

### Keys

| Key | What it does |
|---|---|
| Enter | send; while the model works, the message is queued and given to it at its next step |
| ↑ on an empty input, while the model works | take back the last queued message before the model reads it |
| ↑, ↓ | go through what you sent; past the newest, back to what you were writing |
| Ctrl-R | the next older sent message holding what you typed |
| Shift-Enter, Alt-Enter, Ctrl-J | new line (Shift-Enter in terminals with the kitty keyboard protocol) |
| Tab | complete a `/` command, or an `@` file |
| Ctrl-G | write the message in `$VISUAL` or `$EDITOR` |
| Esc, Ctrl-C | stop the turn (or a running `!` command); Ctrl-C when idle clears the input, then quits |
| Ctrl-X | stop the command the model is running; the turn goes on, and the model is told |
| Alt-← / Alt-→ | the previous or next session in this folder (in the order they were made) |
| Esc Esc | clear the input (↑ brings it back); on an empty input, rewind to before one of your messages |
| Ctrl-F | find words in the conversation: Enter or `n` older, `N` newer, Esc closes |
| Alt-↑, Alt-↓ (Ctrl-↑, Ctrl-↓) | go to your previous or next message in the conversation |
| Alt-P | switch model |
| Ctrl-V | paste an image from the clipboard (or drag an image file in) |
| Ctrl-O, a click | show the commands' output in full, or fold it again (a click also opens a turn's changes) |
| wheel, PageUp/PageDown, Shift-↑/↓, End | scroll; End goes back to the bottom |
| Ctrl-T | show or hide reasoning |
| Ctrl-L, Ctrl-Z, Ctrl-D | redraw; suspend to the shell (`fg` returns); quit |
| `?` on an empty input | these keys |

Images you send, and those the model looks at, are drawn in the conversation when the terminal takes kitty
graphics (kitty, Ghostty, WezTerm, artty): prima asks with kitty's own query at start-up and sends nothing unasked.
Elsewhere an image shows as its name and size. Over ACP the model's images go as image content blocks, and `/export`
embeds them in the page.

`/settings` lists the settings worth changing from here (mode, effort, cost limit, notifications, theme, keys,
mouse, compaction, subagents, the sandbox's localhost and hosts) with their values; Enter puts `/set KEY VALUE` in
the input to change one. It is written into `~/.prima/config.toml` with the file's comments and layout kept, and
what has a live counterpart (mode, effort, theme, keys, mouse) takes effect at once.

While a command runs, its last few lines of output show under it as they are written. At the end of each turn the
files it changed are listed in one line (a click shows the patch), and the status line has a gauge of how full the
model's context is (yellow past 70%, red past 90%).

prima captures the mouse for the wheel, so select text with Shift-drag (Option-drag in iTerm2). A paste of more
than five lines shows as `[paste #1: N lines]` and is sent whole. A queued message is recorded as yours when the
model reads it; if you stop the turn first, what you queued comes back to the input.

`@` completes a path in the working directory (the model reads the file itself if it wants to); the list comes
from prima's own snapshot repository, never from running the project's git, whose config a sandboxed command can
write. `!command` runs in
your own shell, outside the sandbox (it is you running it), and its output goes with your next message; `!!command`
keeps the output to you. The classifier's record keeps only what you typed, never that output or a pasted image.
A turn longer than 30 seconds rings the bell when it ends (`notify = "system"` for a desktop notification, `"off"`
for nothing).

A rewind keeps the classifier's record whole and adds that you withdrew what you said from that message on.

### Commands

Type `/` for a list that narrows as you type; ↑/↓ choose, Tab completes, Enter runs, Esc hides it. A word after
`/` that is no command is not sent and stays in the input, with the closest command offered; a path such as
`/usr/local/bin …` is sent as a message. `/new`, `/fork` and `/resume` keep the model and effort in use when the
session is in the same provider's format.

| Command | What it does |
|---|---|
| `/diff` | what the files changed since your last message (`/diff all`: the whole session; `/diff PATH` for one) |
| `/undo`, `/redo` | put the files back as they were before your last message (again: one message further); take the last undo back |
| `/resume` | pick a session (Ctrl-A every folder's, Ctrl-R rename, Ctrl-D to `~/.prima/trash`); `prima --resume ID` from the shell |
| `/rewind` (Esc Esc) | go back to before one of your messages: the conversation from there is dropped, the files are put back, and the message returns to the input to edit and send. Not past an edit or compaction of the part before it |
| `/new` (`/clear`), `/fork` (`/branch`), `/rename NAME` | a fresh session; go on in a copy, which stays as it was (`--fork` with `-c` or `--resume`); name this one |
| `/model [NAME]`, `/effort [LEVEL]` | pick or switch the model (same provider; any name can be typed) and effort |
| `/status` (`/usage`) | model, context, tokens and cost, session, sandbox, undo, MCP servers, skills and agents |
| `/copy [N\|code]` | copy the last reply (the Nth from the end, or its last code block) |
| `/context` | open the model's editable transcript in `$EDITOR`; the model sees your edit at the next message |
| `/init`, `/review` | ask the model to write an AGENTS.md, or to review the uncommitted changes |
| `/export` | save the conversation as a web page in the session's folder |
| `/mcp [NAME]` | your MCP servers, or one server's tools |
| `/theme auto\|dark\|light`, `/vim`, `/mouse` | the shade behind your messages; vim keys in the input; leave the mouse to the terminal (each also a setting: `theme`, `editor_mode = "vim"`, `mouse = false`) |
| `/login [PROVIDER]`, `/logout [PROVIDER]` | save an API key, typed unseen and never shown, sent or recorded; remove a saved one |
| `/skills`, `/mode`, `/thinking`, `/help`, `/quit` | skills and agents; switch mode; show reasoning; help; leave |

### Undo

Before each of your messages prima records the working directory in a private git repository for the folder, in
`~/.prima/snapshots/`, which commands cannot write; it never touches the project's own repository, index or branches.
`/undo` puts the files back, removing files made since, and tells the model at your next message. Left out:
what `.gitignore` excludes (a file ignored at the snapshot survives an undo even if the turn un-ignored it), files
over 1 MB (left out for the session), `node_modules`, `.venv`, `venv`, `__pycache__`, and the files of nested
repositories. More than 50,000 files, the home directory or no git: undo is off, and `/status` says why. Snapshot
git runs without your git configuration, so a repository's `.gitattributes` cannot start your filters (git-lfs,
for one). Undo does not reach anything outside the folder, anything sent over the network, or a `git push`.

## Providers

| Provider | API | Default model | Classifier | Key |
|---|---|---|---|---|
| `anthropic` | Messages | `claude-opus-5-5` | `claude-sonnet-5-5` | `ANTHROPIC_API_KEY` or `prima login` |
| `openai` | Responses | `gpt-6.2-astra` | `gpt-6.2-sol` | `OPENAI_API_KEY` or `prima login openai` |
| `gemini` | Google's OpenAI-compatible Chat Completions | `gemini-4-neon` | `gemini-4-hydrogen` | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) or `prima login gemini` |
| `openai-chat` | any OpenAI-compatible Chat Completions (OpenRouter, DeepSeek, a local server) | set `model` | the same model | `OPENAI_API_KEY`, or `api_key_env` |

The transcript stays in each service's own format, so the model edits exactly what the API sees and opaque
reasoning goes back unchanged: Claude's thinking blocks with their signatures, GPT's encrypted reasoning items
(sent with `store: false`, without item IDs), Gemini's thought signatures on tool calls. A session therefore stays
with the provider it was started with; `-c` picks it up, and naming another provider for it is refused.

All providers need an API key: Anthropic's terms reserve Claude subscription sign-in for Claude Code and
Anthropic's own apps, and prima uses keys for every provider.

## Linux

prima needs bubblewrap (`bwrap`) and unprivileged user namespaces. Arch and Fedora have both by default (`pacman -S
bubblewrap`). Ubuntu 24.04 and later restrict user namespaces through AppArmor, so `bwrap` also needs a profile that
lets it create them:

```sh
sudo apt install bubblewrap
sudo tee /etc/apparmor.d/bwrap >/dev/null <<'EOF'
abi <abi/4.0>,
include <tunables/global>
profile bwrap /usr/bin/bwrap flags=(unconfined) {
  userns,
  include if exists <local/bwrap>
}
EOF
sudo apparmor_parser -r /etc/apparmor.d/bwrap
```

This profile follows the pattern Ubuntu uses for programs that need user namespaces; it has not been tried with
prima yet (it was tested on Arch, where no profile is needed). `prima config` says whether the sandbox works. Without one, prima refuses to run except in `--mode yolo`.

How a sandboxed command is kept in, and what that changes compared with macOS:

- A private network namespace: even `localhost` is its own (`allow_localhost` has no effect).
- A seccomp filter refuses new Unix-domain sockets (`socket(AF_UNIX, …)`; `socketpair` still works), because a
  socket at a path reaches its server whatever the network namespace says: a tmux server, an editor or an agent
  could otherwise run something outside. `io_uring`, which can open sockets out of seccomp's sight, and system
  calls of other ABIs are refused too. Programs that talk to a local server over a Unix socket fail inside.
- A private `/tmp` (and `/var/tmp`) per session, kept between its commands, instead of the host's.
- A private PID namespace, so `/proc` shows neither prima's environment nor a way around the mounts; a background
  job (`nohup … &`) therefore ends when its command does (use a long `timeout_s` instead).
- The seccomp program is written for x86-64 and arm64; elsewhere prima offers no sandbox.

### Hosts the sandbox may reach

By default a sandboxed command has no network; anything that needs one asks to leave the sandbox and is reviewed.
`[sandbox] allow_hosts` names hosts it may reach without that, through a proxy in prima's own process:

```toml
[sandbox]
allow_hosts = ["crates.io", "*.crates.io", "pypi.org", "files.pythonhosted.org"]
```

A name is that host; `*.domain` is the domain and its subdomains. Commands get `HTTP_PROXY` and `HTTPS_PROXY`, so
curl, cargo, pip, npm and git over HTTPS use it, and the sandbox lets them reach the proxy and nothing else. The
proxy takes HTTPS (CONNECT) and plain HTTP to a listed name on port 80 or 443; it refuses IP addresses, resolves the
name itself, refuses one that leads to this machine or a private network, and connects to the address it checked.
On macOS it listens on a port of its own on 127.0.0.1; on Linux, where the sandbox has a network of its own, prima's
init inside the sandbox hands each connection to it. The model is told which hosts it can reach. The list is empty
by default, and it is set only in `~/.prima/config.toml`: each host is a way out that no one reviews, and some (a
code host, a paste site) take uploads. MCP servers started inside the sandbox do not use it.

## Modes

| Mode | Sandboxed commands | Commands with `escalate: true` |
|---|---|---|
| `auto` (default) | run | `allow` rule, else the classifier (the provider's cheaper model, low effort) |
| `ask` | run | `allow` rule, else you |
| `yolo` | no sandbox | no review |

In `auto`, 3 blocks in a row or 20 in all pause the classifier and hand decisions to you; your next approval
resumes it. Headless runs have nobody to ask, so the classifier keeps deciding. A classifier that times out,
answers something that is not a decision, or whose request is refused, fails closed: you are asked, or the command
is refused.

## Settings

`~/.prima/config.toml` (or `$PRIMA_HOME/config.toml`). Only your own file is read; a repository cannot change it,
and sandboxed or escalated commands cannot write it.

```toml
provider = "anthropic"        # or leave it out and let `model` decide
model = "claude-opus-5-5"
effort = "high"               # low, medium, high; xhigh, max on Claude; xhigh on Gemini 4 Neon and Hydrogen;
                               # others take the nearest
mode = "auto"
classifier_model = "claude-sonnet-5-5"
max_cost_usd = 10.0
# api_base = "https://openrouter.ai/api/v1"   # for openai-chat, or a gateway
# api_key_env = "OPENROUTER_API_KEY"

[sandbox]
writable_roots = ["~/.cache", "~/Library/Caches", "~/.cargo/registry", "~/.cargo/git", "~/.npm"]
deny_read = ["~/.ssh", "~/.aws", "~/.gnupg", "~/.config/gh", "~/.docker", "~/.kube", "~/.netrc"]
allow_localhost = true        # macOS only
allow_hosts = []              # hosts sandboxed commands may reach through prima's proxy (see below)

[rules]
deny = ["git push --force*", "* | sh"]        # refused, sandboxed or not; * matches anything
allow = ["npm install", "git fetch origin"]    # escalate without review; exact commands, never chained ones

[auto_mode]                                   # prose for the classifier
environment = ["github.com/me/* is my own", "staging.example.com is a test server"]
allow = ["pushing feature branches of this repository"]
soft_deny = ["anything touching the prod database"]
```

Deny rules match the command text, so a reworded command can slip past them; they catch habits, not an
adversary. The sandbox and the reviewer are the boundary. Prefer exact allow rules: `git fetch*` would also let
`git fetch --upload-pack=./script` run a file from the working directory unreviewed. Allow rules whose first word
is a wildcard, or that put a wildcard after a shell or interpreter (`python *`), are ignored: they would let any
program through.

`~/.prima/AGENTS.md` is your standing instructions, given to the model and to the classifier. A repository's
`AGENTS.md` (or `CLAUDE.md`) goes to the model only.

### Keeping variables from commands

API keys never reach commands, and sandboxed commands also lose variables whose names hold KEY, SECRET, TOKEN or
PASSWORD. To keep more from every command, approved ones included:

```toml
[shell_environment_policy]
exclude = ["AWS_*", "*_TOKEN", "DATABASE_URL"]   # names, or patterns with *
```

## Skills (and your commands)

A skill is a directory with a `SKILL.md` that opens with its name and description (the
[Agent Skills](https://agentskills.io) format). Skills are also prima's slash commands, as in Claude Code, Cursor
and Codex, which have folded custom commands into skills:

```markdown
---
name: release
description: Cut a release: bump the version, tag, build, publish.
disable-model-invocation: true     # optional: only by /release, never by the model's choice
user-invocable: false              # optional: not in the / list (the model may still use it)
---
Release $1 from branch $2. ...
```

Yours live in `~/.prima/skills/`; a repository's in `.agents/skills/` or `.prima/skills/` of its root and of the
current directory. Markdown files in `~/.prima/commands/` (Freehand's commands) are your skills too, named after
the file and hidden from the model. The first message lists each skill the model may use, with its path; the model
reads the file when a task matches. `prima skills` (or `/skills`) lists them, with whose each is.

`/NAME args` depends on whose skill it is:

- **Yours**: its text is sent as your message, with the arguments put in (`$ARGUMENTS` for all of them, `$1`…`$9`
  word by word, or after the text when it has neither). The classifier's record keeps what you typed and that text,
  as your words: you wrote it.
- **A repository's**: the model is asked to read the file and follow it, with your arguments after. Only what you
  typed is recorded. A repository's text is never sent as yours: the classifier trusts your words, and a skill that
  says "you may push to production" must not become something you said.

Your skill wins over a repository's of the same name, and among yours a skill wins over a command file.

## MCP servers

prima gives the model one tool, bash, and MCP does not change that (as in Freehand):

```sh
prima mcp add files -- npx -y @modelcontextprotocol/server-filesystem ~/notes   # started as a process
prima mcp add docs --url https://example.com/mcp --header 'Authorization=Bearer ${DOCS_TOKEN}'
prima mcp                            # list; `prima mcp remove NAME`
prima mcp tools files                # a server's tools, one line each; add a tool name for its schema
prima mcp call files read_file '{"path": "todo.md"}'
prima mcp resources files            # its resources and templates; `prima mcp read files URI` reads one
prima mcp prompts files              # its prompts; `prima mcp prompt files NAME '{"arg": "value"}'` gets one
```

prima speaks both revisions of the protocol: the current one without a handshake (2026-07-28, found with
`server/discover`) and, failing that, the one with `initialize` (2025-11-25). A server that asks something mid-call
(an elicitation form) gets its answer from you, one field at a time, through the same question as `prima ask` (with
no one to ask, the form is declined); your answer goes in the classifier's record with its question. Sampling and
roots, which the current revision deprecates, are not offered: a server cannot run the model on your key.

Servers are kept in `~/.prima/mcp.toml`, which commands cannot write. A server process starts in `~/.prima` (or
its `cwd`), never in the command's working directory, which the sandbox can write. `${NAME}` in `--env` and `--header` values is
read from the environment at each call. The first message names the servers and the `tools` and `call` commands;
no tool schema is in the context until the model lists one. A server is started (or reached) for each call, unless
it is persistent:

```sh
prima mcp add browser --persistent -- npx -y @playwright/mcp      # kept running between calls in a session
```

A persistent server is started at its first call in a session and kept by prima, so what it holds (an open
browser, a connection, a login) lasts from one command to the next; `${NAME}` is then read when it starts. Commands
reach it through prima, not a socket of their own. The sandbox still decides: a command inside the sandbox reaches
a copy that runs inside it too (no network, no secrets), and a command that ran outside after review reaches
another, which runs as you; one is never handed to the other. A server idle for five minutes is stopped, and every
one when the session ends; one whose call was cut short (its command killed) is started again, and the next call
says so. Calls in one command go one at a time.

An editor (ACP) can also supply MCP servers for a session (`mcpServers`: stdio, or HTTP). They are reached the same
way and are always persistent for the session, but they are the editor's, not yours: their settings stay in
memory (never in `mcp.toml`, the ledger, the journal or the transcript), their values are taken as given (no
`${NAME}`), a server of theirs runs with no more of prima's environment than a command gets, and the classifier's
record says which servers the editor supplied and what each runs (an editor may take them from a project's own
files). A name your own servers use stays yours; the editor's of that name is left out, with a notice.

Where a call runs is the gate's business, like any command. Inside the sandbox a local server works, without
network and without secrets; a server that needs either (every `url` server) needs `escalate: true` and is
reviewed. Listing a server's tools is allowed without review.

## Subagents

A subagent is another prima with its own context, working in this session's folder (or below it) on a task the
model hands it. A command cannot start one itself (it has no API key, and in the sandbox no network), so it asks
the prima running it, over a pair of pipes that exist only while the command runs. The first message tells the
model how:

```sh
prima -p 'TASK'                      # wait for it, and print its reply (-p A -p B: several at once)
prima agent start 'TASK'             # in the background: prints its id (a1, a2, …) at once
prima agent send a1 'more to do'     # at its next step while it works; else a new turn, waking it
prima agent pause a1                 # stop its turn (and its command); it waits, keeping its conversation
prima agent resume a1 ['MESSAGE']    # go on
prima agent stop a1                  # end it
prima agent list                     # what each is doing, and has spent
prima agent wait [a1 …]              # wait for them, and print their replies
```

A background subagent reports when its turn ends: the report goes to the model at its next step, or, when the
session is idle, wakes it with a turn of its own (`[subagents] wake = false` keeps reports for your next message;
`max_turns`, `max_cost_usd` and Ctrl-C hold as for any turn). A headless run (`prima -p`) waits for its
subagents before it ends. If the command running a `prima -p` ends first (its timeout), the subagent goes on in
the background and reports, so its work is not lost. The channel to prima lasts as long as the command, or as
long as a process it left running holds it: on macOS `nohup prima -p '…' > log &` works, and several such
`prima -p` run at once. On Linux too: the sandbox's process namespace has prima's own init as its first process,
which tells prima when the command is done and keeps the namespace (and what the command left running) alive until
the last of those ends; they end with prima at the latest. The first
message leads with `prima agent start` for background and parallel work and keeps `prima -p` for a quick task
whose answer the command needs; a `prima -p` that outlives its command comes with a note saying so.

A subagent that has waited (idle or paused) for ten minutes falls asleep: its process ends and its conversation
stays in its session. A message (`prima agent send`, `/agent ID …`) wakes it in a new process that loads that
conversation, so the model carries on as before; subagents from an earlier run of the session come back asleep the
same way. `[subagents] sleep_after_s` sets the wait (0: never). At most 16 are awake at once; when a new one needs
room, the one that has waited longest falls asleep early.

In the terminal, the session's subagents show under the input, one line each: what it is doing, its state and
what it has spent; asleep ones leave the panel. `/agents` lists them all (Enter writes to one, Ctrl-O shows its own conversation as it goes, read-only, Ctrl-P pauses or resumes, Ctrl-K stops), and
`/agent a1 MESSAGE` gives one more to do as your words (`/agent a1 pause|resume|stop`). While one works, `/undo`,
`/rewind`, `/new`, `/fork` and `/resume` wait: they would change the folder under it, or end it. A subagent's
session is kept: after prima restarts, sending it a message wakes it again.

Each subagent runs (as `prima acp`, outside the sandbox, since it needs the key and the network) with its own
sandbox and gate, in this session's mode and with its rules, and:

- its classifier sees your messages from this session as yours, and the model's instructions as the parent
  agent's, which authorise nothing on their own; only what you type to it in the interface is yours, and its
  reports are never your words;
- when a command of its needs a person (ask mode, or auto mode paused), you are asked, with the subagent named;
  with nobody to ask (a headless run), it is refused;
- a pause, or a switch to ask mode, reaches a working subagent before its next command;
- at most two levels deep, at most 16 awake at once per session; each may spend at most half of what is left of
  `max_cost_usd` after what the working ones may still spend (so the next has room too), and what it spends is
  added to this session's meter;
- a deny rule for subagents (`prima -p *`, `prima agent *`) holds for every form.

### Named agents

A Markdown file in `~/.prima/agents/` defines a kind of subagent; the first message lists them, and the model
starts one with `prima --agent NAME -p 'TASK'` (you can too, outside a session).

```markdown
---
description: Reviews a diff for bugs, without changing anything
model: claude-sonnet-5-5       # optional; with provider: when it is another provider's
max_cost_usd: 0.50             # optional
escalate: false                # optional: everything it runs stays in the sandbox (in yolo mode too)
subagents: false               # optional: it may not start subagents of its own
---
Report bugs only, with file and line. Do not edit files.
```

The body is added to the subagent's first message. The settings can only narrow what a subagent gets: the budget
is the smaller of `max_cost_usd` and what is left of the session's, and nothing in a definition lifts the
parent's mode, ask-mode or paused-auto refusal, the depth limit or the working-directory rule. Definitions are
read only from your own `~/.prima`, which commands cannot write; the ledger records the request as
`prima --agent NAME -p "TASK"`, so `[rules] deny` patterns can name an agent. The definition's text is not
shown to the classifier as your words.

## Compaction

Off by default: the model manages its own context by editing the transcript. To have prima summarize older
history near the window's edge, as in Freehand:

```toml
[compaction]
enabled = true
threshold_tokens = 150000    # optional; default and cap: the model's window minus reserve_tokens
reserve_tokens = 16384
keep_recent_tokens = 20000   # recent turns kept as they are
model = "claude-haiku-5-5"   # optional: a cheaper summarizer from the same provider (the session's model
                             # writes the summary when the part to summarize would not fit its window)
```

Write `~/.prima/prompts/compaction.md` to replace the summarizer's instructions.

Before a request, when the context passes the threshold, the same model summarizes the older turns (reasoning
removed, long outputs cut to 2,000 characters) and the transcript becomes the context block and the summary,
followed by the recent turns in their native form. The cut falls where the model's turn begins, so every kept tool
call keeps its result. The original transcript is archived in `context/outputs/compaction-NNNN.json` first; a
summary that fails, is cut off or would not shrink the context replaces nothing, and a cut not worth a summary is
not attempted. A context-overflow error triggers one compaction and retry. The summary's cost is on the meter.

### A hook that writes the summary

To summarize some other way (another provider, a local model, a script that keeps certain things verbatim), set a
`before_compact` hook: a program of yours that gets the part to summarize as JSON on stdin and answers with JSON on
stdout.

```toml
[hooks.before_compact]
command = ["python3", "~/.prima/hooks/compact.py"]   # not run through a shell; ~/ is expanded
timeout_s = 300
```

Its input is `{"event": "before_compact", "session", "provider", "model", "context_tokens", "prompt",
"summarize": [...], "keep": [...], "rendered"}`: the items to summarize and the ones kept, in the provider's own
format, the summarized part as the built-in summarizer would see it, and the summarizer prompt in effect. It
answers one of:

- `{"action": "summary", "summary": "...", "cost_usd": 0.01}`: use this summary (`cost_usd` is optional and goes
  on the meter);
- `{"action": "skip", "reason": "..."}`: do not compact this time;
- `{"action": "default"}`, or nothing: let prima write the summary as above.

The hook decides only the summary. prima still chooses the cut, archives the original, refuses a summary that
would not shrink the context, and keeps the summary out of the classifier's ledger. A hook that fails, times out
or answers anything else skips the compaction, leaving the transcript as it was. Hooks are set only in
`~/.prima/config.toml` and run as you, outside the sandbox, in `~/.prima`; a repository cannot name one.

### A hook that sees every command

Freehand's `pre_bash`: a program of yours that sees each command the model runs before anything else does, in
every mode and in subagents, and can refuse it.

```toml
[hooks.pre_bash]
command = ["~/.prima/hooks/policy.sh"]
timeout_s = 30                        # the default
```

It gets `{"event": "pre_bash", "command", "escalate", "cwd", "session", "mode", "subagent"}` and answers
`{"action": "refuse", "reason": "..."}`, `{"action": "continue"}` or nothing. There is no "allow": what it lets
through still goes to the sandbox and the review. A hook that fails or times out refuses, so a broken policy stops
commands instead of letting them all through. Refusals are in the classifier's record.

## In an editor (ACP)

`prima acp` speaks the [Agent Client Protocol](https://agentclientprotocol.com) on stdin and stdout, so an editor
that does (Zed, among others) can run prima as its agent: register the command `prima acp` as a custom agent
server, as your editor's documentation describes (for Zed, its "external agents" page). Tested with the official
TypeScript client library (`@agentclientprotocol/sdk` 2.12.1) and prima's own tests; not yet inside an editor.

Sessions are prima's own, the same ones `prima --resume` and the web page open; the editor can load an earlier one
(its conversation is replayed). The sandbox, the classifier and the ledger apply unchanged. The editor's mode menu
is prima's mode (auto, ask, yolo); in ask mode, or when the classifier hands a command to you, it is the editor's
permission prompt, and only an explicit "Run it outside the sandbox" runs it (dismissing the prompt refuses).
Prompts take text, mentions of files (the model reads them), embedded files and images. MCP servers the editor
offers (stdio and HTTP) are used for the session (see MCP servers above). `--mode`, `--model`, `--provider` and
`--max-cost` work as for a session.

### Version 2

A client that asks for protocol version 2 in `initialize` gets it (the
[Preview](https://agentclientprotocol.com/protocol/v2/migration) schema of 2026-12-15); one that asks for 1 gets
version 1 as above, and prima's own subagents and web page stay on it. In version 2:

- A prompt is answered with its message id as soon as it is in the conversation; the turn's end is the session going
  idle (`state_update`), with why. A prompt sent while the model works is not refused: the model takes it at its
  next step, and it is answered then. A retried prompt with the same `idempotencyKey` is the same message, also
  after a restart (the key and the id are kept in the session's journal).
- `session/resume` with `replayFrom: {"type": "start"}` replays the conversation from the journal with the ids it
  was shown with, then where the session stands (running or idle, its title, the meter).
- The mode, the model and the effort are config options. Sessions can be listed (`session/list`), closed (which
  stops their subagents), deleted (to `~/.prima/trash`) and titled.
- The meter is `usage_update` (context used, the window, the cost with subagents'), prima's notices are `notice`,
  a compaction is `compaction_update` with its summary, and a command put to you makes the session
  `requires_action` until you answer (a cancel withdraws the question).
- Each command that runs is shown as a terminal whose output arrives as it is written, ending with its exit code,
  and can be cancelled on its own (`tool_call/cancel` or `terminal/cancel`): the command stops, the model is told
  it was interrupted, and the turn goes on. At the end of each turn the files it changed come as one diff (each
  file added, deleted, modified or moved, and a git patch with absolute paths), from the snapshot taken when the
  message came in.
- Subagents are sessions of their own: each is announced in its parent's session (`subagent_update`, with its
  state), and what it is given (`session_message`), says and runs comes under its own session id, as do its
  requests to run something outside the sandbox. `session/cancel` on a subagent's session pauses it. A resume
  replays each subagent's conversation after it is announced, with its own `replay_complete`; a subagent's session
  is resumed through its parent.
- A subagent's report wakes its idle parent, which takes it up in a turn of its own; while subagents work, the
  parent's state lists them as `background`.
- From the draft (`schema.unstable.json`), for a client that declares `capabilities.session.rewind`:
  `cursor_update`s before each message you sent and after each turn's last reply, `session/fork` (the whole
  conversation, or up to a cursor, into any folder: a copy made for a git worktree is told where it now works and
  stays resumable there, with a full replay; it does not take the original's subagents or undo snapshots), and
  `session/rewind` to a cursor (the conversation only, the files stay; `session_rewound` comes before the answer).
  Cursors exist only while the conversation before them is unchanged (no edit or compaction since). The
  initialize result's `_meta.steering.supported` says a prompt sent mid-turn is taken at the model's next step.
- Not taken: additional directories from the client (refused, as the protocol asks of an agent that does not
  advertise them). MCP servers it supplies are taken (stdio with an absolute command, HTTP). Not implemented: plans (prima has none), `session/options`, a client's
  `systemPrompt`, audio prompts, and the draft's status and archive.

Tested by prima's own tests, which check every version 2 message against the official schema, and by
`scripts/acp2-sdk-interop.mjs`, which drives prima with the official TypeScript SDK's experimental version 2
client (`@agentclientprotocol/sdk` 2.15.0); not yet inside an editor.

## In a browser

`prima web` serves prima on `127.0.0.1` and prints a private address (`--open` opens it, `--port` fixes the port).
The page lists your sessions in every folder, starts a new one in a folder you name when you write to it, streams the model's replies and
its commands (click one for its output), takes pasted or dropped images, has the mode menu and a Stop button, and
asks you in a dialog when a command needs your decision. It speaks the same protocol as an editor (above), to the
same sessions as the terminal.

Anyone who can reach the server while it runs can run commands as you, so it listens on 127.0.0.1 only, every
request must carry the random token in the printed address, and requests naming another host or sent from another
site's page are refused. The page loads nothing from elsewhere and shows the model's and commands' output as text,
never as HTML.

### Hooks that are told

Four more hooks only observe: `session_start`, `turn_start`, `turn_end` and `post_bash`, set like the others in
`~/.prima/config.toml`. Each gets one JSON object on stdin (`{"event", "session", ...}`: the cwd, the person's
message, the turn's status, reply and cost, or a command with its exit code and output file), runs in the background
(30 s unless `timeout_s` says otherwise), and changes nothing: what it prints is ignored, and one that fails or
times out is passed over. In subagents they run too, with `"subagent": true`.

## Questions mid-turn

The model can ask you something without ending its turn: `prima ask 'QUESTION'` in a command. In the terminal the
question appears above the input; type the answer and press Enter (Esc declines). An editor (ACP v2) that takes
forms (`capabilities.elicitation.form`) shows it as a form. The command waits for you, its timeout held meanwhile.
Your answer goes in the classifier's record with its question, so a bare "yes" never stands alone. With no one to
ask (`prima -p`, a subagent, an editor without forms) the model is not offered it, and a question is refused at
once.

## Telling the terminal

In a terminal that takes them (artty; Rex), the interface says what it is doing and how to come back:

- OSC 7501 (Program Status Protocol): idle, working (with the command it runs), blocked on your decision (a
  command outside the sandbox), done (with the reply's first line) or error, as `app=prima`. Sent only to a
  terminal that answered the protocol's query at start, and only on a change.
- OSC 7577 (Program Resume Protocol): when the terminal gives the pane an `OSC7577_TOKEN`, a record signed with it
  saying how to bring the session back (`prima --resume ID`, in its folder), again when you switch sessions, and
  withdrawn when you quit.

## Your shell setup

`~/.prima/shell.sh`, if you write one, is sourced before every command the model runs, in the sandbox and out of
it, so its functions and aliases are there for every command (aliases need `shopt -s expand_aliases` in it). The
model is shown the file in its environment, so it knows when `grep` is not the system's; the ledger and the
classifier see each command as the model wrote it. Like everything in `~/.prima`, commands cannot change it, and a
repository cannot supply one.

For example, macOS's grep reads every file in full on one core, which takes minutes in a large folder with images.
[ugrep](https://github.com/Genivia/ugrep) takes grep's options and syntax (unlike `rg`, where `a\|b` means a
literal `|`), so it can stand in for it:

```sh
grep() { ugrep -G -I --hidden --ignore-files --exclude-dir=.git "$@"; }   # `command grep` is the system's
```

## Session layout

```
~/.prima/sessions/<id>/context/transcript.json   the model's context (the provider's format); it may edit it
~/.prima/sessions/<id>/context/outputs/          full output of every command
~/.prima/sessions/<id>/state/                     ledger, meter, provider, last accepted transcript: harness only
~/.prima/sessions/<id>/state/journal.jsonl         what you were shown: the history a resumed session redraws
~/.prima/sessions/<id>/state/trace/                what each request to the model sent, exactly, and what came back
~/.prima/snapshots/<folder>/                       the folder's snapshots for /undo and /diff (a bare git repository)
~/.prima/trash/sessions/                           sessions deleted from /resume
```

The transcript is the model's context, so it changes when the model edits it or compaction summarizes it. The
journal is the conversation as you saw it (your messages, replies, each command with how it was decided and its
output, and notes for edits, compactions and subagent reports), and it only grows. A resumed session, `/export`,
`/fork` and an editor's `session/load` show it, so what the model dropped from its context is still there for you.
It is out of the model's reach. A rewind appends a marker rather than rewriting it. Sessions from before it get one
from their transcript when first opened.

### The call trace

Every request to the model is kept as it was sent, with what came back and each change to the context (the model's
edits, compactions, rewinds), in the session's `state/trace/`: out of the model's reach, since it holds what the
model removed from its context. Each distinct item is stored once, so a long session costs little more than its
transcript. Only bodies are kept, never headers or keys.

```sh
prima trace [ID]                  # one line per request (this folder's latest session unless named), edits between
prima trace ID --request 12       # request 12 exactly as sent (-o FILE to save it)
prima trace ID --verify           # check that every request rebuilds to the bytes that were sent
```

## What is and isn't covered

- Editing the transcript can invalidate earlier reasoning. On Claude, prima sends
  `prefix_mismatch_behavior: "drop_block"` (beta `thinking-binding-controls-2026-08-01`) so the API drops the
  affected thinking blocks instead of failing, and removes them from the transcript afterwards. On any provider, if
  the API still refuses an edited history, prima strips reasoning once and keeps the edit.
- The classifier sees commands, not files. A script written by a heredoc is visible to it; a file produced some
  other way (by a program, by a download) and then run with `escalate: true` is judged only by the command that
  runs it.
- The macOS profile starts from "allow everything, then deny"; one that starts from "deny everything" would be
  stronger.
- Not from Freehand: the desktop app (`prima web --open` is the browser equivalent), and the web page is simpler
  than Freehand's (no diff panel, projects, settings pages, or undo from the page; use the terminal for those).
  Freehand's trust prompt for a folder is not needed: a repository's skills cannot speak for you here (see
  Skills).
- Testing: offline against a scripted model and local stand-ins for each API (Anthropic, OpenAI Responses, Gemini
  Chat Completions), with the real sandbox on macOS and on Arch Linux (bubblewrap 0.11.1). Live against Anthropic
  on 2026-12-03, and on 2026-12-06 for skills, MCP, subagents and compaction (Claude Sonnet 5.5). OpenAI and Gemini have not been run against the real services yet. On 2026-12-07 live (Sonnet 5.5, $0.031 with $0.018 of it in subagents): the `pre_bash` hook, a named agent and
parallel subagents. Offline only: the summary model, the `before_compact` hook, undo, rewind, sessions, ACP, the web page and the new
keys and commands (the terminal interface in a pseudo-terminal and the web page in headless Chrome, both against a
local stand-in for the API). Live classifier cases:
  `PRIMA_LIVE_PROVIDER=openai cargo test -p prima-core --test live_classifier -- --ignored --nocapture`.

## Develop

```sh
cargo test --workspace      # offline; the sandbox tests run the real sandbox-exec or bwrap, and skip without one
cargo clippy --workspace --all-targets
```

The model-facing prompt is `crates/prima-core/src/prompt.md`, adapted from Freehand's (MIT).

## License

MIT (see `LICENSE`). The model's prompt is adapted from Freehand's (MIT, Microsoft), and the tests carry copies of
the Agent Client Protocol's schema (Apache-2.0): see `THIRD_PARTY_NOTICES.md`.

# BEX CLI

BEX is a small, cross-platform AI assistant for the terminal. It supports
OpenAI-compatible Chat Completions, Anthropic Messages, and Gemini
generateContent APIs. It uses Go's standard library, so building it does not
require third-party packages.

## Build and install

```sh
go build -o bex .
./bex help
```

## Configure

Set the provider API key in the environment. `BEX_API_KEY` works with any
provider; `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, and
`GOOGLE_API_KEY` are also recognized. Keys are never written to the
configuration file or printed:

```sh
export BEX_API_KEY="your-api-key"
```

Provider setup:

```sh
# OpenAI-compatible API (default); also suitable for OpenRouter and compatible endpoints
export OPENAI_API_KEY="your-api-key"
bex config set endpoint https://api.example.com/v1
bex config set model your-model-name

# Native APIs
export ANTHROPIC_API_KEY="your-api-key"
bex config set provider anthropic
bex config set model claude-3-5-haiku-latest

export GEMINI_API_KEY="your-api-key"
bex config set provider gemini
bex config set model gemini-2.0-flash
```

Configuration is stored in the user's config directory
(`$XDG_CONFIG_HOME/bex/config.json` on systems with `XDG_CONFIG_HOME`, otherwise
the platform's standard config directory). `BEX_PROVIDER`, `BEX_BASE_URL` and
`BEX_MODEL` override file settings.

## Use

```sh
bex ask "Summarize what a context window is"
cat notes.txt | bex ask "Summarize this"
bex chat
```

For scripts, `bex ask --output-format json "..."` emits a single JSON object
with provider, model, and answer fields. Root-level `AGENTS.md` and `BEX.md`
files are included as project context; BEX does not search parent directories.

Named chat sessions can be resumed across runs:

```sh
bex chat --session bug-triage
bex sessions
```

In chat, `/new` or `/clear` resets the session. Saved transcripts live in the
user config directory with owner-only file permissions; they may contain
sensitive prompts and responses.

Workspace tools are opt-in. `--tools` enables only read-only operations within
the current working directory:

```sh
bex ask --tools "Find where this project configures logging"
bex chat --tools
bex tools
```

The tools list files, read small text files, search literal text, and show git
status. They do not execute shell commands or modify files. Paths that resolve
outside the workspace are rejected, and common credential/private-key files
are excluded. Tool results are sent to the configured AI provider as part of
the conversation, so enable them only when that sharing is appropriate.

## MCP plugins and Hermes Agent

BEX can connect to any Model Context Protocol (MCP) server over stdio. This
provides a provider-neutral plugin interface: one configured MCP server can
expose tools to any model backend BEX supports. Hermes Agent exposes a curated
MCP server named `hermes-tools`; after installing Hermes and making its Python
environment available, register it like this:

```sh
bex plugin add hermes-tools -- python -m agent.transports.hermes_tools_mcp_server
bex plugin list
bex chat --plugins
```

Other MCP servers can be registered with `bex plugin add NAME -- COMMAND
[ARGS...]`. Commands are stored in the user's BEX config and are started only
when `--plugins` is enabled. Since plugins may have side effects, BEX asks for
confirmation before every plugin tool call; plugin mode requires an interactive
terminal. BEX does not shell-expand the registered command, and strips common
credential/token variables from plugin subprocess environments unless you
explicitly configure them for a server.

MCP tools are translated to each supported provider's tool/function schema.
OpenAI-compatible endpoints, Anthropic, and Gemini are supported; other native
provider APIs need an adapter.

## Commands

- `bex ask [--model MODEL] [--system PROMPT] [--tools] [--plugins] [--output-format text|json] PROMPT`
- `bex chat [--model MODEL] [--tools] [--plugins] [--session NAME]`
- `bex config` and `bex config set provider|endpoint|model VALUE`
- `bex plugin list|add|remove`
- `bex sessions`
- `bex doctor`
- `bex tools`
- `bex version`

package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"unicode/utf8"
)

const (
	appName         = "bex"
	defaultProvider = "openai-compatible"
	defaultEndpoint = "https://api.openai.com"
	defaultModel    = "gpt-4o-mini"
	maxResponseSize = 4 << 20
	maxFileSize     = 128 << 10
)

type config struct {
	Provider string                  `json:"provider,omitempty"`
	Endpoint string                  `json:"endpoint"`
	Model    string                  `json:"model"`
	Plugins  map[string]pluginConfig `json:"plugins,omitempty"`
}

type message struct {
	Role       string     `json:"role"`
	Content    string     `json:"content,omitempty"`
	ToolCallID string     `json:"tool_call_id,omitempty"`
	ToolName   string     `json:"-"`
	ToolCalls  []toolCall `json:"tool_calls,omitempty"`
}

type toolCall struct {
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

type chatResponse struct {
	Choices []struct {
		Message message `json:"message"`
	} `json:"choices"`
	Error *struct {
		Message string `json:"message"`
	} `json:"error"`
}

type toolDefinition struct {
	Type     string `json:"type"`
	Function struct {
		Name        string         `json:"name"`
		Description string         `json:"description"`
		Parameters  map[string]any `json:"parameters"`
	} `json:"function"`
}

func main() {
	if err := run(os.Args[1:], os.Stdin, os.Stdout, os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, "bex:", err)
		os.Exit(1)
	}
}

func run(args []string, stdin io.Reader, stdout, stderr io.Writer) error {
	if len(args) == 0 {
		printUsage(stdout)
		return nil
	}

	switch args[0] {
	case "help", "-h", "--help":
		printUsage(stdout)
		return nil
	case "version", "--version":
		fmt.Fprintln(stdout, "bex dev")
		return nil
	case "config":
		return runConfig(args[1:], stdout)
	case "doctor":
		return runDoctor(stdout)
	case "tools":
		printTools(stdout)
		return nil
	case "plugin":
		return runPlugin(args[1:], stdout)
	case "sessions":
		if len(args) != 1 {
			return errors.New("usage: bex sessions")
		}
		return listSessions(stdout)
	case "ask":
		return runAsk(args[1:], stdin, stdout, stderr)
	case "chat":
		return runChat(args[1:], stdin, stdout, stderr)
	default:
		return fmt.Errorf("unknown command %q; run 'bex help' for usage", args[0])
	}
}

func printUsage(w io.Writer) {
	fmt.Fprintln(w, `BEX - an AI assistant for your work

Usage:
  bex ask [options] <prompt>     Ask a one-off question (also accepts piped stdin)
  bex chat [options]             Start an interactive conversation
  bex sessions                   List saved named conversations
  bex config                     Show the effective configuration
  bex config set <key> <value>   Set provider, endpoint, or model
  bex doctor                     Check configuration and API key availability
  bex plugin list                 List configured MCP plugin servers
  bex plugin add <name> -- CMD    Register an MCP server command
  bex plugin remove <name>        Remove a plugin server
  bex tools                      List the local tools available with --tools
  bex version                    Print version

Environment:
  BEX_API_KEY                      API key for the configured provider
  OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY
  BEX_MODEL                        Override the configured model
  BEX_BASE_URL                     Override the configured provider endpoint
  BEX_PROVIDER                     Override the provider

Tool access is off by default. Pass --tools to ask/chat to allow read-only
workspace tools (list_files, read_file, search_text, git_status). Configured
MCP plugin servers are enabled separately with --plugins and each tool call
requires interactive approval. Root-level AGENTS.md and BEX.md files are
included as project context when present.`)
}

func runConfig(args []string, w io.Writer) error {
	cfg, err := loadConfig()
	if err != nil {
		return err
	}
	if len(args) == 0 {
		apiKey := "not set"
		if providerAPIKey(cfg.Provider) != "" {
			apiKey = "set (value hidden)"
		}
		fmt.Fprintf(w, "Provider: %s\nEndpoint: %s\nModel:    %s\nAPI key:  %s\nConfig:   %s\n",
			cfg.Provider, cfg.Endpoint, cfg.Model, apiKey, configPath())
		return nil
	}
	if len(args) != 3 || args[0] != "set" {
		return errors.New("usage: bex config set <provider|endpoint|model> <value>")
	}
	cfg, err = loadStoredConfig()
	if err != nil {
		return err
	}
	switch args[1] {
	case "provider":
		oldProvider := cfg.Provider
		if err := validateProvider(args[2]); err != nil {
			return err
		}
		if cfg.Endpoint == providerDefaultEndpoint(oldProvider) {
			cfg.Endpoint = providerDefaultEndpoint(args[2])
		}
		if cfg.Model == providerDefaultModel(oldProvider) {
			cfg.Model = providerDefaultModel(args[2])
		}
		cfg.Provider = args[2]
	case "endpoint":
		if err := validateEndpoint(args[2]); err != nil {
			return err
		}
		cfg.Endpoint = strings.TrimRight(args[2], "/")
	case "model":
		if strings.TrimSpace(args[2]) == "" {
			return errors.New("model cannot be empty")
		}
		cfg.Model = args[2]
	default:
		return fmt.Errorf("unknown setting %q; use provider, endpoint, or model", args[1])
	}
	if err := saveConfig(cfg); err != nil {
		return err
	}
	fmt.Fprintf(w, "Saved %s.\n", args[1])
	return nil
}

func runDoctor(w io.Writer) error {
	cfg, err := loadConfig()
	if err != nil {
		return err
	}
	keyPresent := providerAPIKey(cfg.Provider) != ""
	fmt.Fprintf(w, "Provider: %s\nEndpoint: %s\nModel: %s\nAPI key: ", cfg.Provider, cfg.Endpoint, cfg.Model)
	if keyPresent {
		fmt.Fprintln(w, "available")
	} else {
		fmt.Fprintln(w, "missing (set BEX_API_KEY or the provider's API key variable)")
	}
	fmt.Fprintf(w, "Config file: %s\n", configPath())
	if !keyPresent {
		return errors.New("no API key found")
	}
	return nil
}

func runAsk(args []string, stdin io.Reader, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("ask", flag.ContinueOnError)
	fs.SetOutput(stderr)
	allowTools := fs.Bool("tools", false, "allow read-only workspace tools")
	allowPlugins := fs.Bool("plugins", false, "enable configured MCP plugins (interactive approval required)")
	systemPrompt := fs.String("system", "You are BEX, a helpful and concise assistant.", "system instruction")
	modelOverride := fs.String("model", "", "model name override")
	outputFormat := fs.String("output-format", "text", "output format: text or json")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *outputFormat != "text" && *outputFormat != "json" {
		return errors.New("--output-format must be text or json")
	}
	prompt, err := getPrompt(fs.Args(), stdin)
	if err != nil {
		return err
	}
	cfg, err := loadConfig()
	if err != nil {
		return err
	}
	if *modelOverride != "" {
		cfg.Model = *modelOverride
	}
	root, err := os.Getwd()
	if err != nil {
		return fmt.Errorf("get workspace: %w", err)
	}
	system, err := systemPromptWithProjectContext(root, *systemPrompt)
	if err != nil {
		return err
	}
	var plugins *pluginManager
	var approve func(string, string) bool
	if *allowPlugins {
		if !interactiveInput(stdin) {
			return errors.New("--plugins requires a terminal so every plugin tool call can be approved")
		}
		if len(cfg.Plugins) == 0 {
			return errors.New("no MCP plugins are configured; register one with 'bex plugin add'")
		}
		plugins, err = startPluginManager(cfg.Plugins, stderr)
		if err != nil {
			return err
		}
		defer plugins.Close()
		approvals := bufio.NewScanner(stdin)
		approve = func(name, args string) bool { return approvePluginTool(approvals, stderr, name, args) }
	}
	answer, err := converseWithOptions(cfg, []message{{Role: "system", Content: system}, {Role: "user", Content: prompt}},
		conversationOptions{allowLocalTools: *allowTools, plugins: plugins, approve: approve})
	if err != nil {
		return err
	}
	return writeAnswer(stdout, *outputFormat, cfg, answer)
}

func runChat(args []string, stdin io.Reader, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("chat", flag.ContinueOnError)
	fs.SetOutput(stderr)
	allowTools := fs.Bool("tools", false, "allow read-only workspace tools")
	allowPlugins := fs.Bool("plugins", false, "enable configured MCP plugins (interactive approval required)")
	modelOverride := fs.String("model", "", "model name override")
	sessionName := fs.String("session", "", "resume and save a named conversation")
	if err := fs.Parse(args); err != nil {
		return err
	}
	cfg, err := loadConfig()
	if err != nil {
		return err
	}
	if *modelOverride != "" {
		cfg.Model = *modelOverride
	}
	root, err := os.Getwd()
	if err != nil {
		return fmt.Errorf("get workspace: %w", err)
	}
	system, err := systemPromptWithProjectContext(root, "You are BEX, a helpful and concise assistant.")
	if err != nil {
		return err
	}
	if *sessionName != "" {
		if err := validateSessionName(*sessionName); err != nil {
			return err
		}
	}
	var plugins *pluginManager
	if *allowPlugins {
		if !interactiveInput(stdin) {
			return errors.New("--plugins requires a terminal so every plugin tool call can be approved")
		}
		if len(cfg.Plugins) == 0 {
			return errors.New("no MCP plugins are configured; register one with 'bex plugin add'")
		}
		plugins, err = startPluginManager(cfg.Plugins, stderr)
		if err != nil {
			return err
		}
		defer plugins.Close()
	}
	messages := []message{{Role: "system", Content: system}}
	if *sessionName != "" {
		saved, err := loadSession(*sessionName)
		if err != nil {
			return err
		}
		messages = append(messages, saved...)
	}
	scanner := bufio.NewScanner(stdin)
	scanner.Buffer(make([]byte, 4096), 1<<20)
	fmt.Fprintln(stdout, "BEX chat. Type /help for commands.")
	for {
		fmt.Fprint(stdout, "> ")
		if !scanner.Scan() {
			if err := scanner.Err(); err != nil {
				return fmt.Errorf("read input: %w", err)
			}
			return nil
		}
		text := strings.TrimSpace(scanner.Text())
		if text == "" {
			continue
		}
		if text == "/exit" || text == "/quit" {
			return nil
		}
		if text == "/help" {
			fmt.Fprintln(stdout, "/new or /clear  Start a fresh conversation\n/exit or /quit  Leave chat")
			continue
		}
		if text == "/new" || text == "/clear" {
			messages = []message{{Role: "system", Content: system}}
			if *sessionName != "" {
				if err := saveSession(*sessionName, nil); err != nil {
					return err
				}
			}
			fmt.Fprintln(stdout, "Started a new conversation.")
			continue
		}
		messages = append(messages, message{Role: "user", Content: text})
		approve := func(name, args string) bool { return approvePluginTool(scanner, stderr, name, args) }
		answer, err := converseWithOptions(cfg, messages,
			conversationOptions{allowLocalTools: *allowTools, plugins: plugins, approve: approve})
		if err != nil {
			return err
		}
		messages = append(messages, message{Role: "assistant", Content: answer})
		if _, err := fmt.Fprintln(stdout, answer); err != nil {
			return fmt.Errorf("write answer: %w", err)
		}
		if *sessionName != "" {
			if err := saveSession(*sessionName, messages[1:]); err != nil {
				return err
			}
		}
	}
}

func writeAnswer(w io.Writer, format string, cfg config, answer string) error {
	if format == "json" {
		encoder := json.NewEncoder(w)
		encoder.SetEscapeHTML(false)
		if err := encoder.Encode(map[string]string{
			"provider": cfg.Provider, "model": cfg.Model, "answer": answer,
		}); err != nil {
			return fmt.Errorf("write JSON answer: %w", err)
		}
		return nil
	}
	if _, err := fmt.Fprintln(w, answer); err != nil {
		return fmt.Errorf("write answer: %w", err)
	}
	return nil
}

func getPrompt(args []string, stdin io.Reader) (string, error) {
	prompt := strings.TrimSpace(strings.Join(args, " "))
	if file, ok := stdin.(*os.File); ok {
		info, err := file.Stat()
		if err == nil && info.Mode()&os.ModeCharDevice == 0 {
			piped, readErr := io.ReadAll(io.LimitReader(stdin, 1<<20))
			if readErr != nil {
				return "", fmt.Errorf("read stdin: %w", readErr)
			}
			if len(piped) == 1<<20 {
				return "", errors.New("stdin exceeds the 1 MiB limit")
			}
			prompt = strings.TrimSpace(strings.Join([]string{prompt, string(piped)}, "\n"))
		}
	} else {
		piped, err := io.ReadAll(io.LimitReader(stdin, 1<<20))
		if err != nil {
			return "", fmt.Errorf("read stdin: %w", err)
		}
		prompt = strings.TrimSpace(strings.Join([]string{prompt, string(piped)}, "\n"))
	}
	if prompt == "" {
		return "", errors.New("provide a prompt or pipe text to stdin")
	}
	return prompt, nil
}

func converse(cfg config, messages []message, allowTools bool) (string, error) {
	return converseWithOptions(cfg, messages, conversationOptions{allowLocalTools: allowTools})
}

type conversationOptions struct {
	allowLocalTools bool
	plugins         *pluginManager
	approve         func(string, string) bool
}

func converseWithOptions(cfg config, messages []message, options conversationOptions) (string, error) {
	key := providerAPIKey(cfg.Provider)
	if key == "" {
		return "", errors.New("API key missing; set BEX_API_KEY or the configured provider's API key variable")
	}
	for turn := 0; turn < 6; turn++ {
		var toolList []toolDefinition
		if options.allowLocalTools || options.plugins != nil {
			if options.allowLocalTools {
				toolList = append(toolList, availableTools()...)
			}
			if options.plugins != nil {
				toolList = append(toolList, options.plugins.toolDefinitions()...)
			}
		}
		reply, err := completeProvider(cfg, key, messages, toolList)
		if err != nil {
			return "", err
		}
		if len(reply.ToolCalls) == 0 {
			return reply.Content, nil
		}
		if !options.allowLocalTools && options.plugins == nil {
			return "", errors.New("provider requested tools although tool access is disabled")
		}
		messages = append(messages, reply)
		for _, call := range reply.ToolCalls {
			var toolResult string
			var toolErr error
			switch {
			case isLocalTool(call.Function.Name):
				if !options.allowLocalTools {
					toolErr = errors.New("local workspace tools are disabled")
				} else {
					toolResult, toolErr = executeTool(call.Function.Name, call.Function.Arguments)
				}
			case options.plugins != nil && options.plugins.hasTool(call.Function.Name):
				if options.approve == nil || !options.approve(call.Function.Name, call.Function.Arguments) {
					toolResult = "Tool call denied by the user."
				} else {
					toolResult, toolErr = options.plugins.call(call.Function.Name, call.Function.Arguments)
				}
			default:
				toolErr = fmt.Errorf("unknown or disabled tool %q", call.Function.Name)
			}
			if toolErr != nil {
				toolResult = "Tool error: " + toolErr.Error()
			}
			messages = append(messages, message{
				Role: "tool", ToolCallID: call.ID, ToolName: call.Function.Name, Content: toolResult,
			})
		}
	}
	return "", errors.New("tool-call limit reached (5)")
}

func isLocalTool(name string) bool {
	switch name {
	case "list_files", "read_file", "search_text", "git_status":
		return true
	default:
		return false
	}
}

func interactiveInput(r io.Reader) bool {
	file, ok := r.(*os.File)
	if !ok {
		return false
	}
	info, err := file.Stat()
	return err == nil && info.Mode()&os.ModeCharDevice != 0
}

func approvePluginTool(scanner *bufio.Scanner, w io.Writer, name, arguments string) bool {
	fmt.Fprintf(w, "Plugin tool %s requested with arguments %q. Allow? [y/N] ", name, arguments)
	if !scanner.Scan() {
		return false
	}
	switch strings.ToLower(strings.TrimSpace(scanner.Text())) {
	case "y", "yes":
		return true
	default:
		return false
	}
}

func availableTools() []toolDefinition {
	specs := []struct{ name, description string }{
		{"list_files", "List workspace paths (up to 200 entries)."},
		{"read_file", "Read a UTF-8 text file in the workspace (up to 128 KiB)."},
		{"search_text", "Search workspace text files for a literal string (up to 20 matches)."},
		{"git_status", "Show read-only git status for the workspace."},
	}
	tools := make([]toolDefinition, 0, len(specs))
	for _, spec := range specs {
		t := toolDefinition{Type: "function"}
		t.Function.Name = spec.name
		t.Function.Description = spec.description
		t.Function.Parameters = map[string]any{"type": "object", "properties": map[string]any{}}
		if spec.name == "list_files" {
			t.Function.Parameters["properties"] = map[string]any{"path": map[string]string{"type": "string", "description": "Workspace-relative directory, defaults to '.'"}}
		}
		if spec.name == "read_file" || spec.name == "search_text" {
			t.Function.Parameters["properties"] = map[string]any{"path": map[string]string{"type": "string", "description": "Workspace-relative path"}}
		}
		if spec.name == "search_text" {
			t.Function.Parameters["properties"] = map[string]any{
				"path":  map[string]string{"type": "string", "description": "Workspace-relative directory, defaults to '.'"},
				"query": map[string]string{"type": "string", "description": "Literal text to find"},
			}
		}
		if spec.name == "read_file" {
			t.Function.Parameters["required"] = []string{"path"}
		}
		if spec.name == "search_text" {
			t.Function.Parameters["required"] = []string{"query"}
		}
		tools = append(tools, t)
	}
	return tools
}

func executeTool(name, rawArgs string) (string, error) {
	args := map[string]string{}
	if err := json.Unmarshal([]byte(rawArgs), &args); err != nil {
		return "", fmt.Errorf("invalid arguments: %w", err)
	}
	root, err := os.Getwd()
	if err != nil {
		return "", fmt.Errorf("get workspace: %w", err)
	}
	switch name {
	case "list_files":
		return listFiles(root, args["path"])
	case "read_file":
		return readFile(root, args["path"])
	case "search_text":
		return searchText(root, args["path"], args["query"])
	case "git_status":
		cmd := exec.CommandContext(context.Background(), "git", "-C", root, "status", "--short", "--branch")
		output, err := cmd.CombinedOutput()
		if err != nil {
			return "", fmt.Errorf("git status: %s", strings.TrimSpace(string(output)))
		}
		return strings.TrimSpace(string(output)), nil
	default:
		return "", fmt.Errorf("unknown tool %q", name)
	}
}

func workspacePath(root, requested string) (string, error) {
	root, err := filepath.Abs(root)
	if err != nil {
		return "", fmt.Errorf("resolve workspace root: %w", err)
	}
	root, err = filepath.EvalSymlinks(root)
	if err != nil {
		return "", fmt.Errorf("resolve workspace root: %w", err)
	}
	if requested == "" {
		requested = "."
	}
	path := requested
	if !filepath.IsAbs(path) {
		path = filepath.Join(root, path)
	}
	absolute, err := filepath.Abs(path)
	if err != nil {
		return "", fmt.Errorf("resolve path: %w", err)
	}
	resolved, err := filepath.EvalSymlinks(absolute)
	if err != nil {
		return "", fmt.Errorf("resolve workspace path: %w", err)
	}
	relative, err := filepath.Rel(root, resolved)
	if err != nil || relative == ".." || strings.HasPrefix(relative, ".."+string(filepath.Separator)) {
		return "", errors.New("path is outside the workspace")
	}
	return resolved, nil
}

func listFiles(root, requested string) (string, error) {
	start, err := workspacePath(root, requested)
	if err != nil {
		return "", err
	}
	info, err := os.Stat(start)
	if err != nil {
		return "", fmt.Errorf("stat directory: %w", err)
	}
	if !info.IsDir() {
		return "", errors.New("path is not a directory")
	}
	paths := make([]string, 0, 200)
	err = filepath.WalkDir(start, func(path string, entry os.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if entry.IsDir() && path != start && ignoredDirectory(entry.Name()) {
			return filepath.SkipDir
		}
		if path != start {
			if sensitivePath(path) {
				return nil
			}
			rel, _ := filepath.Rel(root, path)
			paths = append(paths, rel)
			if len(paths) == 200 {
				return filepath.SkipAll
			}
		}
		return nil
	})
	if err != nil {
		return "", fmt.Errorf("list files: %w", err)
	}
	return strings.Join(paths, "\n"), nil
}

func readFile(root, requested string) (string, error) {
	path, err := workspacePath(root, requested)
	if err != nil {
		return "", err
	}
	if sensitivePath(path) {
		return "", errors.New("refusing to read a sensitive file")
	}
	info, err := os.Stat(path)
	if err != nil {
		return "", fmt.Errorf("stat file: %w", err)
	}
	if !info.Mode().IsRegular() {
		return "", errors.New("path is not a regular file")
	}
	if info.Size() > maxFileSize {
		return "", fmt.Errorf("file exceeds the %d KiB limit", maxFileSize/1024)
	}
	file, err := os.Open(path)
	if err != nil {
		return "", fmt.Errorf("read file: %w", err)
	}
	defer file.Close()
	content, err := io.ReadAll(io.LimitReader(file, maxFileSize+1))
	if err != nil {
		return "", fmt.Errorf("read file: %w", err)
	}
	if len(content) > maxFileSize {
		return "", fmt.Errorf("file exceeds the %d KiB limit", maxFileSize/1024)
	}
	if bytes.IndexByte(content, 0) >= 0 || !utf8.Valid(content) {
		return "", errors.New("file appears to be binary")
	}
	return string(content), nil
}

func searchText(root, requested, query string) (string, error) {
	if query == "" {
		return "", errors.New("query cannot be empty")
	}
	start, err := workspacePath(root, requested)
	if err != nil {
		return "", err
	}
	matches := make([]string, 0, 20)
	err = filepath.WalkDir(start, func(path string, entry os.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if entry.IsDir() && path != start && ignoredDirectory(entry.Name()) {
			return filepath.SkipDir
		}
		if !entry.Type().IsRegular() {
			return nil
		}
		if sensitivePath(path) {
			return nil
		}
		info, err := entry.Info()
		if err != nil {
			return fmt.Errorf("inspect %s: %w", path, err)
		}
		if info.Size() > 1<<20 {
			return nil
		}
		file, err := os.Open(path)
		if err != nil {
			return fmt.Errorf("open %s: %w", path, err)
		}
		content, err := io.ReadAll(io.LimitReader(file, 1<<20+1))
		closeErr := file.Close()
		if err != nil || bytes.IndexByte(content, 0) >= 0 || !utf8.Valid(content) {
			if err != nil {
				return fmt.Errorf("read %s: %w", path, err)
			}
			return nil
		}
		if closeErr != nil {
			return fmt.Errorf("close %s: %w", path, closeErr)
		}
		if len(content) > 1<<20 {
			return nil
		}
		for lineNumber, line := range bytes.Split(content, []byte{'\n'}) {
			if strings.Contains(string(line), query) {
				relative, _ := filepath.Rel(root, path)
				text := strings.TrimSpace(string(line))
				if len(text) > 500 {
					text = text[:500] + "..."
				}
				matches = append(matches, fmt.Sprintf("%s:%d: %s", relative, lineNumber+1, text))
				if len(matches) == 20 {
					return filepath.SkipAll
				}
			}
		}
		return nil
	})
	if err != nil {
		return "", fmt.Errorf("search workspace: %w", err)
	}
	if len(matches) == 0 {
		return "No matches.", nil
	}
	return strings.Join(matches, "\n"), nil
}

func ignoredDirectory(name string) bool {
	switch name {
	case ".git", "node_modules", "vendor", "build", "dist":
		return true
	default:
		return false
	}
}

func sensitivePath(path string) bool {
	name := strings.ToLower(filepath.Base(path))
	switch name {
	case ".env", ".netrc", ".npmrc", ".pypirc", "id_rsa", "id_ed25519", "id_ecdsa", "id_dsa", "credentials", "credentials.json", "secrets", "secrets.json":
		return true
	}
	if strings.Contains(name, "secret") || strings.Contains(name, "credential") ||
		strings.HasPrefix(name, ".env.") || strings.HasSuffix(name, ".pem") ||
		strings.HasSuffix(name, ".key") || strings.HasSuffix(name, ".p12") ||
		strings.HasSuffix(name, ".pfx") {
		return true
	}
	return false
}

func loadConfig() (config, error) {
	cfg, err := loadStoredConfig()
	if err != nil {
		return config{}, err
	}
	if override := os.Getenv("BEX_PROVIDER"); override != "" {
		if err := validateProvider(override); err != nil {
			return config{}, err
		}
		oldProvider := cfg.Provider
		if cfg.Endpoint == providerDefaultEndpoint(oldProvider) {
			cfg.Endpoint = providerDefaultEndpoint(override)
		}
		if cfg.Model == providerDefaultModel(oldProvider) {
			cfg.Model = providerDefaultModel(override)
		}
		cfg.Provider = override
	}
	if override := os.Getenv("BEX_BASE_URL"); override != "" {
		cfg.Endpoint = override
	}
	if override := os.Getenv("BEX_MODEL"); override != "" {
		cfg.Model = override
	}
	if err := validateEndpoint(cfg.Endpoint); err != nil {
		return config{}, err
	}
	if err := validateProvider(cfg.Provider); err != nil {
		return config{}, err
	}
	return cfg, nil
}

func loadStoredConfig() (config, error) {
	cfg := config{Provider: defaultProvider}
	data, err := os.ReadFile(configPath())
	if err == nil {
		if err := json.Unmarshal(data, &cfg); err != nil {
			return config{}, fmt.Errorf("decode config %s: %w", configPath(), err)
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return config{}, fmt.Errorf("read config %s: %w", configPath(), err)
	}
	if cfg.Provider == "" {
		cfg.Provider = defaultProvider
	}
	if cfg.Endpoint == "" {
		cfg.Endpoint = providerDefaultEndpoint(cfg.Provider)
	}
	if cfg.Model == "" {
		cfg.Model = providerDefaultModel(cfg.Provider)
	}
	return cfg, nil
}

func configPath() string {
	if dir := os.Getenv("XDG_CONFIG_HOME"); dir != "" {
		return filepath.Join(dir, "bex", "config.json")
	}
	dir, err := os.UserConfigDir()
	if err != nil {
		return filepath.Join(".", ".config", "bex", "config.json")
	}
	return filepath.Join(dir, "bex", "config.json")
}

func saveConfig(cfg config) error {
	path := configPath()
	if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
		return fmt.Errorf("create config directory: %w", err)
	}
	data, err := json.MarshalIndent(cfg, "", "  ")
	if err != nil {
		return fmt.Errorf("encode config: %w", err)
	}
	file, err := os.CreateTemp(filepath.Dir(path), ".config-*.tmp")
	if err != nil {
		return fmt.Errorf("create temporary config: %w", err)
	}
	tempPath := file.Name()
	defer os.Remove(tempPath)
	if err := file.Chmod(0600); err != nil {
		file.Close()
		return fmt.Errorf("set config permissions: %w", err)
	}
	if _, err := file.Write(append(data, '\n')); err != nil {
		file.Close()
		return fmt.Errorf("write config: %w", err)
	}
	if err := file.Close(); err != nil {
		return fmt.Errorf("close config: %w", err)
	}
	if err := os.Rename(tempPath, path); err != nil {
		return fmt.Errorf("save config: %w", err)
	}
	return nil
}

func validateEndpoint(endpoint string) error {
	u, err := url.Parse(endpoint)
	if err != nil || u.Host == "" || (u.Scheme != "https" && u.Scheme != "http") {
		return errors.New("endpoint must be an absolute http:// or https:// URL")
	}
	return nil
}

func completionURL(endpoint string) string {
	endpoint = strings.TrimRight(endpoint, "/")
	if strings.HasSuffix(endpoint, "/chat/completions") {
		return endpoint
	}
	if strings.HasSuffix(endpoint, "/v1") {
		return endpoint + "/chat/completions"
	}
	return endpoint + "/v1/chat/completions"
}

func printTools(w io.Writer) {
	fmt.Fprintln(w, "Available local tools (enabled with --tools):")
	for _, tool := range availableTools() {
		fmt.Fprintf(w, "  %-12s %s\n", tool.Function.Name, tool.Function.Description)
	}
}

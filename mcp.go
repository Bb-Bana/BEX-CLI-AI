package main

import (
	"bufio"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"sort"
	"strings"
	"time"
)

const mcpProtocolVersion = "2025-06-18"

type pluginConfig struct {
	Command string            `json:"command"`
	Args    []string          `json:"args,omitempty"`
	Env     map[string]string `json:"env,omitempty"`
}

type pluginManager struct {
	servers map[string]*mcpServer
	tools   map[string]pluginToolRef
}

type pluginToolRef struct {
	server   *mcpServer
	toolName string
}

type mcpServer struct {
	command   *exec.Cmd
	stdin     io.WriteCloser
	messages  chan mcpReadResult
	nextID    int
	tools     []toolDefinition
	toolNames map[string]string
}

type mcpReadResult struct {
	line []byte
	err  error
}

type mcpEnvelope struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id,omitempty"`
	Method  string          `json:"method,omitempty"`
	Params  json.RawMessage `json:"params,omitempty"`
	Result  json.RawMessage `json:"result,omitempty"`
	Error   *struct {
		Code    int    `json:"code"`
		Message string `json:"message"`
	} `json:"error,omitempty"`
}

type mcpTool struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	InputSchema map[string]any `json:"inputSchema"`
}

func runPlugin(args []string, w io.Writer) error {
	if len(args) == 0 || args[0] == "list" {
		if len(args) > 1 {
			return errors.New("usage: bex plugin list")
		}
		cfg, err := loadStoredConfig()
		if err != nil {
			return err
		}
		names := make([]string, 0, len(cfg.Plugins))
		for name := range cfg.Plugins {
			names = append(names, name)
		}
		sort.Strings(names)
		if len(names) == 0 {
			fmt.Fprintln(w, "No MCP plugins configured.")
			return nil
		}
		for _, name := range names {
			plugin := cfg.Plugins[name]
			fmt.Fprintf(w, "%s\t%s %s\n", name, plugin.Command, strings.Join(plugin.Args, " "))
		}
		return nil
	}

	cfg, err := loadStoredConfig()
	if err != nil {
		return err
	}
	if cfg.Plugins == nil {
		cfg.Plugins = make(map[string]pluginConfig)
	}
	switch args[0] {
	case "add":
		if len(args) < 4 || args[2] != "--" {
			return errors.New("usage: bex plugin add <name> -- <command> [args...]")
		}
		name := args[1]
		if !validPluginName(name) {
			return errors.New("plugin name must be 1-32 letters, digits, hyphens, or underscores")
		}
		if _, exists := cfg.Plugins[name]; exists {
			return fmt.Errorf("plugin %q is already configured", name)
		}
		cfg.Plugins[name] = pluginConfig{Command: args[3], Args: append([]string(nil), args[4:]...)}
	case "remove":
		if len(args) != 2 {
			return errors.New("usage: bex plugin remove <name>")
		}
		if _, exists := cfg.Plugins[args[1]]; !exists {
			return fmt.Errorf("plugin %q is not configured", args[1])
		}
		delete(cfg.Plugins, args[1])
	default:
		return fmt.Errorf("unknown plugin command %q; use list, add, or remove", args[0])
	}
	if err := saveConfig(cfg); err != nil {
		return err
	}
	fmt.Fprintf(w, "Plugin configuration saved.\n")
	return nil
}

func validPluginName(name string) bool {
	if len(name) == 0 || len(name) > 32 {
		return false
	}
	for _, r := range name {
		if !(r >= 'a' && r <= 'z') && !(r >= 'A' && r <= 'Z') &&
			!(r >= '0' && r <= '9') && r != '-' && r != '_' {
			return false
		}
	}
	return true
}

func pluginProcessEnvironment(overrides map[string]string) []string {
	values := make(map[string]string)
	for _, entry := range os.Environ() {
		key, value, ok := strings.Cut(entry, "=")
		if ok && !sensitiveEnvironmentKey(key) {
			values[key] = value
		}
	}
	for key, value := range overrides {
		values[key] = value
	}
	keys := make([]string, 0, len(values))
	for key := range values {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	env := make([]string, 0, len(keys))
	for _, key := range keys {
		env = append(env, key+"="+values[key])
	}
	return env
}

func sensitiveEnvironmentKey(key string) bool {
	normalized := strings.ToUpper(key)
	return strings.HasSuffix(normalized, "_API_KEY") ||
		strings.HasSuffix(normalized, "_TOKEN") ||
		strings.Contains(normalized, "SECRET") ||
		strings.Contains(normalized, "PASSWORD") ||
		normalized == "GH_TOKEN" || normalized == "GITHUB_TOKEN" ||
		normalized == "AWS_ACCESS_KEY_ID" || normalized == "AWS_SECRET_ACCESS_KEY"
}

func startPluginManager(configs map[string]pluginConfig, stderr io.Writer) (*pluginManager, error) {
	manager := &pluginManager{servers: make(map[string]*mcpServer), tools: make(map[string]pluginToolRef)}
	names := make([]string, 0, len(configs))
	for name := range configs {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		cfg := configs[name]
		if !validPluginName(name) || strings.TrimSpace(cfg.Command) == "" {
			manager.Close()
			return nil, fmt.Errorf("invalid MCP plugin configuration for %q", name)
		}
		server, err := startMCPServer(name, cfg, stderr)
		if err != nil {
			manager.Close()
			return nil, fmt.Errorf("start MCP plugin %q: %w", name, err)
		}
		manager.servers[name] = server
		for _, tool := range server.tools {
			toolName := tool.Function.Name
			if _, exists := manager.tools[toolName]; exists {
				manager.Close()
				return nil, fmt.Errorf("MCP plugins produce a duplicate tool name %q", toolName)
			}
			manager.tools[toolName] = pluginToolRef{server: server, toolName: server.toolNames[toolName]}
		}
	}
	return manager, nil
}

func startMCPServer(name string, cfg pluginConfig, stderr io.Writer) (*mcpServer, error) {
	cmd := exec.Command(cfg.Command, cfg.Args...)
	cmd.Env = pluginProcessEnvironment(cfg.Env)
	cmd.Stderr = stderr
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, fmt.Errorf("open stdin: %w", err)
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, fmt.Errorf("open stdout: %w", err)
	}
	server := &mcpServer{
		command: cmd, stdin: stdin, messages: make(chan mcpReadResult, 128),
		toolNames: make(map[string]string),
	}
	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("execute %q: %w", cfg.Command, err)
	}
	go server.readMessages(stdout)
	if _, err := server.request("initialize", map[string]any{
		"protocolVersion": mcpProtocolVersion,
		"capabilities":    map[string]any{},
		"clientInfo":      map[string]string{"name": "bex", "version": "dev"},
	}); err != nil {
		server.stop()
		return nil, fmt.Errorf("initialize: %w", err)
	}
	if err := server.notify("notifications/initialized", map[string]any{}); err != nil {
		server.stop()
		return nil, fmt.Errorf("send initialized notification: %w", err)
	}
	result, err := server.request("tools/list", map[string]any{})
	if err != nil {
		server.stop()
		return nil, fmt.Errorf("list tools: %w", err)
	}
	var response struct {
		Tools []mcpTool `json:"tools"`
	}
	if err := json.Unmarshal(result, &response); err != nil {
		server.stop()
		return nil, fmt.Errorf("decode tools/list: %w", err)
	}
	for _, tool := range response.Tools {
		if strings.TrimSpace(tool.Name) == "" {
			server.stop()
			return nil, errors.New("server returned a tool with no name")
		}
		if tool.InputSchema == nil {
			tool.InputSchema = map[string]any{"type": "object", "properties": map[string]any{}}
		}
		if schemaType, _ := tool.InputSchema["type"].(string); schemaType != "object" {
			server.stop()
			return nil, fmt.Errorf("tool %q input schema must have type object", tool.Name)
		}
		toolDefinition := toolDefinition{Type: "function"}
		toolDefinition.Function.Name = pluginFunctionName(name, tool.Name)
		toolDefinition.Function.Description = tool.Description
		toolDefinition.Function.Parameters = tool.InputSchema
		server.tools = append(server.tools, toolDefinition)
		server.toolNames[toolDefinition.Function.Name] = tool.Name
	}
	return server, nil
}

func (s *mcpServer) readMessages(r io.Reader) {
	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 4096), maxResponseSize)
	for scanner.Scan() {
		line := append([]byte(nil), scanner.Bytes()...)
		s.messages <- mcpReadResult{line: line}
	}
	err := scanner.Err()
	if err == nil {
		err = io.EOF
	}
	s.messages <- mcpReadResult{err: err}
	close(s.messages)
}

func (s *mcpServer) request(method string, params any) (json.RawMessage, error) {
	s.nextID++
	id := s.nextID
	if err := s.write(map[string]any{"jsonrpc": "2.0", "id": id, "method": method, "params": params}); err != nil {
		return nil, err
	}
	timer := time.NewTimer(30 * time.Second)
	defer timer.Stop()
	for {
		select {
		case item, ok := <-s.messages:
			if !ok || item.err != nil {
				if item.err == nil {
					item.err = io.EOF
				}
				return nil, fmt.Errorf("read MCP response: %w", item.err)
			}
			var envelope mcpEnvelope
			if err := json.Unmarshal(item.line, &envelope); err != nil {
				return nil, fmt.Errorf("decode MCP response: %w", err)
			}
			if len(envelope.ID) == 0 || string(envelope.ID) != fmt.Sprint(id) {
				continue
			}
			if envelope.Error != nil {
				return nil, fmt.Errorf("MCP error %d: %s", envelope.Error.Code, envelope.Error.Message)
			}
			if len(envelope.Result) == 0 {
				return nil, errors.New("MCP response has no result")
			}
			return envelope.Result, nil
		case <-timer.C:
			return nil, fmt.Errorf("timed out waiting for %s response", method)
		}
	}
}

func (s *mcpServer) notify(method string, params any) error {
	return s.write(map[string]any{"jsonrpc": "2.0", "method": method, "params": params})
}

func (s *mcpServer) write(value any) error {
	data, err := json.Marshal(value)
	if err != nil {
		return fmt.Errorf("encode MCP request: %w", err)
	}
	data = append(data, '\n')
	if _, err := s.stdin.Write(data); err != nil {
		return fmt.Errorf("write MCP request: %w", err)
	}
	return nil
}

func (s *mcpServer) call(toolName, arguments string) (string, error) {
	if !json.Valid([]byte(arguments)) {
		return "", errors.New("tool arguments are not valid JSON")
	}
	var args map[string]any
	if err := json.Unmarshal([]byte(arguments), &args); err != nil {
		return "", fmt.Errorf("decode tool arguments: %w", err)
	}
	result, err := s.request("tools/call", map[string]any{"name": toolName, "arguments": args})
	if err != nil {
		return "", err
	}
	var response struct {
		Content []struct {
			Type string `json:"type"`
			Text string `json:"text"`
		} `json:"content"`
		IsError bool `json:"isError"`
	}
	if err := json.Unmarshal(result, &response); err != nil {
		return "", fmt.Errorf("decode tools/call: %w", err)
	}
	var output []string
	for _, item := range response.Content {
		if item.Type == "text" {
			output = append(output, item.Text)
		} else {
			output = append(output, string(result))
			break
		}
	}
	text := strings.Join(output, "\n")
	if response.IsError {
		return "", fmt.Errorf("plugin tool returned an error: %s", text)
	}
	return text, nil
}

func (s *mcpServer) stop() {
	if s.stdin != nil {
		_ = s.stdin.Close()
	}
	if s.command == nil || s.command.Process == nil {
		return
	}
	wait := make(chan struct{})
	go func() {
		_ = s.command.Wait()
		close(wait)
	}()
	select {
	case <-wait:
	case <-time.After(time.Second):
		_ = s.command.Process.Kill()
		<-wait
	}
}

func (m *pluginManager) toolDefinitions() []toolDefinition {
	var tools []toolDefinition
	names := make([]string, 0, len(m.servers))
	for name := range m.servers {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		tools = append(tools, m.servers[name].tools...)
	}
	return tools
}

func (m *pluginManager) hasTool(name string) bool {
	_, ok := m.tools[name]
	return ok
}

func (m *pluginManager) call(functionName, arguments string) (string, error) {
	ref, ok := m.tools[functionName]
	if !ok {
		return "", fmt.Errorf("unknown plugin tool %q", functionName)
	}
	return ref.server.call(ref.toolName, arguments)
}

func (m *pluginManager) Close() {
	if m == nil {
		return
	}
	for _, server := range m.servers {
		server.stop()
	}
}

func pluginFunctionName(serverName, toolName string) string {
	var builder strings.Builder
	builder.WriteString("mcp_")
	for _, r := range strings.ToLower(serverName + "_" + toolName) {
		if r >= 'a' && r <= 'z' || r >= '0' && r <= '9' || r == '_' {
			builder.WriteRune(r)
		} else {
			builder.WriteByte('_')
		}
	}
	name := builder.String()
	if len(name) <= 64 {
		return name
	}
	hash := sha256.Sum256([]byte(serverName + "\x00" + toolName))
	return name[:55] + "_" + hex.EncodeToString(hash[:4])
}

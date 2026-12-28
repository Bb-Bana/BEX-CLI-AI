package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestCompletionURL(t *testing.T) {
	tests := map[string]string{
		"https://api.example.test":                         "https://api.example.test/v1/chat/completions",
		"https://api.example.test/v1/":                     "https://api.example.test/v1/chat/completions",
		"https://api.example.test/custom/chat/completions": "https://api.example.test/custom/chat/completions",
	}
	for input, want := range tests {
		if got := completionURL(input); got != want {
			t.Errorf("completionURL(%q) = %q, want %q", input, got, want)
		}
	}
}

func TestWorkspacePathRejectsOutsideAndSymlink(t *testing.T) {
	root := t.TempDir()
	outside := t.TempDir()
	if _, err := workspacePath(root, outside); err == nil {
		t.Fatal("expected absolute outside path to be rejected")
	}
	target := filepath.Join(outside, "secret.txt")
	if err := os.WriteFile(target, []byte("secret"), 0600); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(root, "external-link")
	if err := os.Symlink(target, link); err != nil {
		t.Skipf("symlinks are unavailable: %v", err)
	}
	if _, err := workspacePath(root, link); err == nil {
		t.Fatal("expected symlink escaping workspace to be rejected")
	}
}

func TestReadFileLimitsAndRejectsBinary(t *testing.T) {
	root := t.TempDir()
	binaryPath := filepath.Join(root, "binary.dat")
	if err := os.WriteFile(binaryPath, []byte{'a', 0, 'b'}, 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := readFile(root, "binary.dat"); err == nil || !strings.Contains(err.Error(), "binary") {
		t.Fatalf("readFile binary error = %v, want binary error", err)
	}
	largePath := filepath.Join(root, "large.txt")
	if err := os.WriteFile(largePath, make([]byte, maxFileSize+1), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := readFile(root, "large.txt"); err == nil || !strings.Contains(err.Error(), "limit") {
		t.Fatalf("readFile large file error = %v, want size limit", err)
	}
}

func TestWorkspaceToolsDoNotExposeSensitiveFiles(t *testing.T) {
	root := t.TempDir()
	if err := os.WriteFile(filepath.Join(root, ".env"), []byte("API_KEY=secret-value"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := readFile(root, ".env"); err == nil || !strings.Contains(err.Error(), "sensitive") {
		t.Fatalf("readFile .env error = %v, want sensitive-file error", err)
	}
	matches, err := searchText(root, ".", "secret-value")
	if err != nil {
		t.Fatalf("searchText: %v", err)
	}
	if matches != "No matches." {
		t.Fatalf("searchText exposed sensitive file: %q", matches)
	}
	files, err := listFiles(root, ".")
	if err != nil {
		t.Fatalf("listFiles: %v", err)
	}
	if strings.Contains(files, ".env") {
		t.Fatalf("listFiles exposed sensitive filename: %q", files)
	}
}

func TestRunHelpAndEmptyPrompt(t *testing.T) {
	var out, stderr strings.Builder
	if err := run([]string{"help"}, strings.NewReader(""), &out, &stderr); err != nil {
		t.Fatalf("run help: %v", err)
	}
	if !strings.Contains(out.String(), "bex ask") {
		t.Fatalf("help output missing ask command: %s", out.String())
	}
	if _, err := getPrompt(nil, strings.NewReader(" \n")); err == nil {
		t.Fatal("expected empty prompt to fail")
	}
}

func TestConverseUsesOpenAICompatibleEndpoint(t *testing.T) {
	t.Setenv("BEX_API_KEY", "test-token")
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" {
			t.Errorf("request path = %q", r.URL.Path)
		}
		if got := r.Header.Get("Authorization"); got != "Bearer test-token" {
			t.Errorf("authorization = %q", got)
		}
		fmt.Fprint(w, `{"choices":[{"message":{"role":"assistant","content":"Hello"}}]}`)
	}))
	defer server.Close()

	answer, err := converse(config{Endpoint: server.URL, Model: "test-model"},
		[]message{{Role: "user", Content: "Hi"}}, false)
	if err != nil {
		t.Fatalf("converse: %v", err)
	}
	if answer != "Hello" {
		t.Fatalf("answer = %q, want Hello", answer)
	}
}

func TestMCPPluginToolsAreDiscoveredAndCalled(t *testing.T) {
	manager, err := startPluginManager(map[string]pluginConfig{
		"fixture": {
			Command: os.Args[0],
			Args:    []string{"-test.run=TestMCPHelperProcess"},
			Env:     map[string]string{"BEX_MCP_HELPER": "1"},
		},
	}, os.Stderr)
	if err != nil {
		t.Fatalf("startPluginManager: %v", err)
	}
	defer manager.Close()

	const toolName = "mcp_fixture_echo"
	if !manager.hasTool(toolName) {
		t.Fatalf("plugin tool %q was not discovered", toolName)
	}
	tools := manager.toolDefinitions()
	if len(tools) != 1 || tools[0].Function.Name != toolName {
		t.Fatalf("tool definitions = %#v", tools)
	}
	result, err := manager.call(toolName, `{"text":"hello"}`)
	if err != nil {
		t.Fatalf("plugin call: %v", err)
	}
	if result != "echo:hello" {
		t.Fatalf("plugin result = %q, want echo:hello", result)
	}
}

func TestMCPHelperProcess(t *testing.T) {
	if os.Getenv("BEX_MCP_HELPER") != "1" {
		return
	}
	scanner := bufio.NewScanner(os.Stdin)
	encoder := json.NewEncoder(os.Stdout)
	for scanner.Scan() {
		var request struct {
			ID     json.RawMessage `json:"id"`
			Method string          `json:"method"`
			Params struct {
				Name      string         `json:"name"`
				Arguments map[string]any `json:"arguments"`
			} `json:"params"`
		}
		if err := json.Unmarshal(scanner.Bytes(), &request); err != nil {
			os.Exit(2)
		}
		if len(request.ID) == 0 {
			continue
		}
		var result any
		switch request.Method {
		case "initialize":
			result = map[string]any{
				"protocolVersion": mcpProtocolVersion,
				"capabilities":    map[string]any{"tools": map[string]any{}},
				"serverInfo":      map[string]string{"name": "fixture", "version": "1"},
			}
		case "tools/list":
			result = map[string]any{"tools": []any{map[string]any{
				"name": "echo", "description": "Echo a text value.",
				"inputSchema": map[string]any{
					"type": "object", "properties": map[string]any{
						"text": map[string]any{"type": "string"},
					}, "required": []string{"text"},
				},
			}}}
		case "tools/call":
			result = map[string]any{"content": []any{map[string]any{
				"type": "text", "text": "echo:" + fmt.Sprint(request.Params.Arguments["text"]),
			}}}
		default:
			os.Exit(3)
		}
		if err := encoder.Encode(map[string]any{"jsonrpc": "2.0", "id": request.ID, "result": result}); err != nil {
			os.Exit(4)
		}
	}
	os.Exit(0)
}

func TestAnthropicNativeToolCalling(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/messages" {
			t.Errorf("Anthropic path = %q", r.URL.Path)
		}
		if r.Header.Get("x-api-key") != "anthropic-test-key" {
			t.Errorf("Anthropic key header missing")
		}
		if r.Header.Get("anthropic-version") == "" {
			t.Error("Anthropic version header missing")
		}
		var body struct {
			Tools []struct {
				Name string `json:"name"`
			} `json:"tools"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("decode Anthropic request: %v", err)
		}
		if len(body.Tools) != 4 || body.Tools[1].Name != "read_file" {
			t.Errorf("Anthropic tools = %#v", body.Tools)
		}
		fmt.Fprint(w, `{"content":[{"type":"tool_use","id":"call-1","name":"read_file","input":{"path":"README.md"}}]}`)
	}))
	defer server.Close()

	reply, err := completeAnthropic(
		config{Provider: "anthropic", Endpoint: server.URL, Model: "claude-test"},
		"anthropic-test-key",
		[]message{{Role: "system", Content: "Be helpful"}, {Role: "user", Content: "Read README"}},
		availableTools(),
	)
	if err != nil {
		t.Fatalf("completeAnthropic: %v", err)
	}
	if len(reply.ToolCalls) != 1 || reply.ToolCalls[0].Function.Name != "read_file" {
		t.Fatalf("Anthropic reply = %#v", reply)
	}
}

func TestGeminiNativeToolCalling(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1beta/models/gemini-test:generateContent" {
			t.Errorf("Gemini path = %q", r.URL.Path)
		}
		if r.URL.Query().Get("key") != "gemini-test-key" {
			t.Error("Gemini API key query parameter missing")
		}
		var body struct {
			Tools []struct {
				Declarations []struct {
					Name string `json:"name"`
				} `json:"functionDeclarations"`
			} `json:"tools"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("decode Gemini request: %v", err)
		}
		if len(body.Tools) != 1 || len(body.Tools[0].Declarations) != 1 ||
			body.Tools[0].Declarations[0].Name != "mcp_fixture_echo" {
			t.Errorf("Gemini tools = %#v", body.Tools)
		}
		fmt.Fprint(w, `{"candidates":[{"content":{"parts":[{"functionCall":{"name":"mcp_fixture_echo","args":{"text":"hello"}}}]}}]}`)
	}))
	defer server.Close()

	reply, err := completeGemini(
		config{Provider: "gemini", Endpoint: server.URL, Model: "gemini-test"},
		"gemini-test-key",
		[]message{{Role: "user", Content: "Echo hello"}},
		[]toolDefinition{{
			Type: "function",
			Function: struct {
				Name        string         `json:"name"`
				Description string         `json:"description"`
				Parameters  map[string]any `json:"parameters"`
			}{Name: "mcp_fixture_echo", Parameters: map[string]any{"type": "object"}},
		}},
	)
	if err != nil {
		t.Fatalf("completeGemini: %v", err)
	}
	if len(reply.ToolCalls) != 1 || reply.ToolCalls[0].Function.Name != "mcp_fixture_echo" {
		t.Fatalf("Gemini reply = %#v", reply)
	}
}

func TestProviderConfigSwitchUpdatesDefaultEndpointAndModel(t *testing.T) {
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	t.Setenv("BEX_PROVIDER", "")
	t.Setenv("BEX_BASE_URL", "")
	t.Setenv("BEX_MODEL", "")
	var output strings.Builder
	if err := runConfig([]string{"set", "provider", "anthropic"}, &output); err != nil {
		t.Fatalf("runConfig: %v", err)
	}
	cfg, err := loadStoredConfig()
	if err != nil {
		t.Fatalf("loadStoredConfig: %v", err)
	}
	if cfg.Provider != "anthropic" || cfg.Endpoint != providerDefaultEndpoint("anthropic") ||
		cfg.Model != providerDefaultModel("anthropic") {
		t.Fatalf("stored provider config = %#v", cfg)
	}
}

func TestPluginToolApprovalFlowThroughProvider(t *testing.T) {
	t.Setenv("BEX_API_KEY", "provider-key")
	manager, err := startPluginManager(map[string]pluginConfig{
		"fixture": {
			Command: os.Args[0],
			Args:    []string{"-test.run=TestMCPHelperProcess"},
			Env:     map[string]string{"BEX_MCP_HELPER": "1"},
		},
	}, os.Stderr)
	if err != nil {
		t.Fatalf("startPluginManager: %v", err)
	}
	defer manager.Close()

	requests := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests++
		var body struct {
			Messages []struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"messages"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("decode provider request: %v", err)
		}
		if requests == 1 {
			fmt.Fprint(w, `{"choices":[{"message":{"role":"assistant","tool_calls":[{"id":"call-1","type":"function","function":{"name":"mcp_fixture_echo","arguments":"{\"text\":\"hello\"}"}}]}}]}`)
			return
		}
		foundToolResult := false
		for _, item := range body.Messages {
			if item.Role == "tool" && item.Content == "echo:hello" {
				foundToolResult = true
			}
		}
		if !foundToolResult {
			t.Error("second provider request did not include the MCP tool result")
		}
		fmt.Fprint(w, `{"choices":[{"message":{"role":"assistant","content":"complete"}}]}`)
	}))
	defer server.Close()

	answer, err := converseWithOptions(
		config{Provider: "openai-compatible", Endpoint: server.URL, Model: "test-model"},
		[]message{{Role: "user", Content: "Echo hello"}},
		conversationOptions{
			plugins: manager,
			approve: func(string, string) bool { return true },
		},
	)
	if err != nil {
		t.Fatalf("converseWithOptions: %v", err)
	}
	if answer != "complete" || requests != 2 {
		t.Fatalf("answer=%q, requests=%d", answer, requests)
	}
}

func TestPluginProcessEnvironmentExcludesSecretsUnlessConfigured(t *testing.T) {
	t.Setenv("BEX_API_KEY", "parent-provider-key")
	t.Setenv("EXAMPLE_TOKEN", "parent-token")
	env := strings.Join(pluginProcessEnvironment(nil), "\n")
	if strings.Contains(env, "parent-provider-key") || strings.Contains(env, "parent-token") {
		t.Fatal("plugin subprocess environment inherited a parent credential")
	}
	env = strings.Join(pluginProcessEnvironment(map[string]string{"BEX_API_KEY": "plugin-specific-key"}), "\n")
	if !strings.Contains(env, "BEX_API_KEY=plugin-specific-key") {
		t.Fatal("explicit plugin environment override was not kept")
	}
}

func TestProjectContextLoadsOnlyWorkspaceFiles(t *testing.T) {
	root := t.TempDir()
	if err := os.WriteFile(filepath.Join(root, "AGENTS.md"), []byte("Use Go."), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "BEX.md"), []byte("Prefer small changes."), 0600); err != nil {
		t.Fatal(err)
	}
	prompt, err := systemPromptWithProjectContext(root, "You are BEX.")
	if err != nil {
		t.Fatalf("systemPromptWithProjectContext: %v", err)
	}
	for _, want := range []string{"You are BEX.", "AGENTS.md", "Use Go.", "BEX.md", "Prefer small changes."} {
		if !strings.Contains(prompt, want) {
			t.Errorf("project prompt missing %q", want)
		}
	}
}

func TestSessionRoundTripUsesPrivateFile(t *testing.T) {
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	want := []message{
		{Role: "user", Content: "Keep this locally"},
		{Role: "assistant", Content: "Saved."},
	}
	if err := saveSession("work-1", want); err != nil {
		t.Fatalf("saveSession: %v", err)
	}
	got, err := loadSession("work-1")
	if err != nil {
		t.Fatalf("loadSession: %v", err)
	}
	if len(got) != len(want) || got[0].Content != want[0].Content || got[1].Content != want[1].Content {
		t.Fatalf("loaded session = %#v", got)
	}
	dir, err := sessionDirectory()
	if err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(filepath.Join(dir, "work-1.json"))
	if err != nil {
		t.Fatal(err)
	}
	if gotMode := info.Mode().Perm(); gotMode != 0600 {
		t.Fatalf("session mode = %04o, want 0600", gotMode)
	}
	if err := validateSessionName("../outside"); err == nil {
		t.Fatal("expected invalid session name to be rejected")
	}
}

func TestWriteAnswerJSON(t *testing.T) {
	var out strings.Builder
	err := writeAnswer(&out, "json", config{Provider: "gemini", Model: "test"}, "<answer>")
	if err != nil {
		t.Fatalf("writeAnswer: %v", err)
	}
	var result map[string]string
	if err := json.Unmarshal([]byte(out.String()), &result); err != nil {
		t.Fatalf("decode answer JSON: %v", err)
	}
	if result["provider"] != "gemini" || result["model"] != "test" || result["answer"] != "<answer>" {
		t.Fatalf("answer JSON = %#v", result)
	}
}

func TestGeminiFunctionResponseUsesToolName(t *testing.T) {
	_, contents, err := toGeminiContents([]message{
		{Role: "assistant", ToolCalls: []toolCall{{
			ID: "call-1", Type: "function",
			Function: struct {
				Name      string `json:"name"`
				Arguments string `json:"arguments"`
			}{Name: "mcp_fixture_echo", Arguments: `{"text":"hello"}`},
		}}},
		{Role: "tool", ToolName: "mcp_fixture_echo", ToolCallID: "call-1", Content: "echo:hello"},
	})
	if err != nil {
		t.Fatalf("toGeminiContents: %v", err)
	}
	data, err := json.Marshal(contents)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(data), `"functionResponse":{"name":"mcp_fixture_echo"`) {
		t.Fatalf("Gemini function response missing tool name: %s", data)
	}
}

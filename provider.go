package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"
)

func validateProvider(name string) error {
	switch name {
	case "openai-compatible", "anthropic", "gemini":
		return nil
	default:
		return fmt.Errorf("unsupported provider %q; choose openai-compatible, anthropic, or gemini", name)
	}
}

func providerDefaultEndpoint(provider string) string {
	switch provider {
	case "anthropic":
		return "https://api.anthropic.com"
	case "gemini":
		return "https://generativelanguage.googleapis.com/v1beta"
	default:
		return defaultEndpoint
	}
}

func providerDefaultModel(provider string) string {
	switch provider {
	case "anthropic":
		return "claude-3-5-haiku-latest"
	case "gemini":
		return "gemini-2.0-flash"
	default:
		return defaultModel
	}
}

func providerAPIKey(provider string) string {
	if key := os.Getenv("BEX_API_KEY"); key != "" {
		return key
	}
	switch provider {
	case "anthropic":
		return os.Getenv("ANTHROPIC_API_KEY")
	case "gemini":
		if key := os.Getenv("GEMINI_API_KEY"); key != "" {
			return key
		}
		return os.Getenv("GOOGLE_API_KEY")
	default:
		return os.Getenv("OPENAI_API_KEY")
	}
}

func completeProvider(cfg config, key string, messages []message, tools []toolDefinition) (message, error) {
	switch cfg.Provider {
	case "anthropic":
		return completeAnthropic(cfg, key, messages, tools)
	case "gemini":
		return completeGemini(cfg, key, messages, tools)
	case "openai-compatible", "":
		return completeOpenAICompatible(cfg, key, messages, tools)
	default:
		return message{}, fmt.Errorf("unsupported provider %q", cfg.Provider)
	}
}

func completeOpenAICompatible(cfg config, key string, messages []message, tools []toolDefinition) (message, error) {
	requestBody := map[string]any{"model": cfg.Model, "messages": messages}
	if len(tools) > 0 {
		requestBody["tools"] = tools
		requestBody["tool_choice"] = "auto"
	}
	body, err := json.Marshal(requestBody)
	if err != nil {
		return message{}, fmt.Errorf("encode API request: %w", err)
	}
	responseBody, err := providerPost(completionURL(cfg.Endpoint), key, "openai-compatible", body)
	if err != nil {
		return message{}, err
	}
	var result chatResponse
	if err := json.Unmarshal(responseBody, &result); err != nil {
		return message{}, fmt.Errorf("decode provider response: %w", err)
	}
	if result.Error != nil {
		return message{}, fmt.Errorf("provider error: %s", result.Error.Message)
	}
	if len(result.Choices) == 0 {
		return message{}, errors.New("provider response contained no choices")
	}
	return result.Choices[0].Message, nil
}

func completeAnthropic(cfg config, key string, messages []message, tools []toolDefinition) (message, error) {
	system, anthropicMessages, err := toAnthropicMessages(messages)
	if err != nil {
		return message{}, err
	}
	requestBody := map[string]any{
		"model": cfg.Model, "max_tokens": 4096, "messages": anthropicMessages,
	}
	if system != "" {
		requestBody["system"] = system
	}
	if len(tools) > 0 {
		anthropicTools := make([]map[string]any, 0, len(tools))
		for _, tool := range tools {
			anthropicTools = append(anthropicTools, map[string]any{
				"name": tool.Function.Name, "description": tool.Function.Description,
				"input_schema": tool.Function.Parameters,
			})
		}
		requestBody["tools"] = anthropicTools
		requestBody["tool_choice"] = map[string]string{"type": "auto"}
	}
	body, err := json.Marshal(requestBody)
	if err != nil {
		return message{}, fmt.Errorf("encode Anthropic request: %w", err)
	}
	responseBody, err := providerPost(anthropicURL(cfg.Endpoint), key, "anthropic", body)
	if err != nil {
		return message{}, err
	}
	var result struct {
		Content []struct {
			Type  string          `json:"type"`
			Text  string          `json:"text"`
			ID    string          `json:"id"`
			Name  string          `json:"name"`
			Input json.RawMessage `json:"input"`
		} `json:"content"`
	}
	if err := json.Unmarshal(responseBody, &result); err != nil {
		return message{}, fmt.Errorf("decode Anthropic response: %w", err)
	}
	reply := message{Role: "assistant"}
	for _, block := range result.Content {
		switch block.Type {
		case "text":
			reply.Content += block.Text
		case "tool_use":
			arguments := "{}"
			if len(block.Input) > 0 {
				arguments = string(block.Input)
			}
			call := toolCall{ID: block.ID, Type: "function"}
			call.Function.Name, call.Function.Arguments = block.Name, arguments
			reply.ToolCalls = append(reply.ToolCalls, call)
		}
	}
	return reply, nil
}

func toAnthropicMessages(messages []message) (string, []map[string]any, error) {
	var system []string
	var converted []map[string]any
	for i := 0; i < len(messages); i++ {
		current := messages[i]
		switch current.Role {
		case "system":
			system = append(system, current.Content)
		case "tool":
			var results []map[string]any
			for i < len(messages) && messages[i].Role == "tool" {
				results = append(results, map[string]any{
					"type": "tool_result", "tool_use_id": messages[i].ToolCallID, "content": messages[i].Content,
				})
				i++
			}
			i--
			converted = append(converted, map[string]any{"role": "user", "content": results})
		case "assistant":
			if len(current.ToolCalls) == 0 {
				converted = append(converted, map[string]any{"role": "assistant", "content": current.Content})
				continue
			}
			var blocks []any
			if current.Content != "" {
				blocks = append(blocks, map[string]any{"type": "text", "text": current.Content})
			}
			for _, call := range current.ToolCalls {
				var input map[string]any
				if err := json.Unmarshal([]byte(call.Function.Arguments), &input); err != nil {
					return "", nil, fmt.Errorf("decode tool arguments for %s: %w", call.Function.Name, err)
				}
				blocks = append(blocks, map[string]any{
					"type": "tool_use", "id": call.ID, "name": call.Function.Name, "input": input,
				})
			}
			converted = append(converted, map[string]any{"role": "assistant", "content": blocks})
		case "user":
			converted = append(converted, map[string]any{"role": "user", "content": current.Content})
		default:
			return "", nil, fmt.Errorf("unsupported conversation role %q for Anthropic", current.Role)
		}
	}
	return strings.Join(system, "\n\n"), converted, nil
}

func completeGemini(cfg config, key string, messages []message, tools []toolDefinition) (message, error) {
	system, contents, err := toGeminiContents(messages)
	if err != nil {
		return message{}, err
	}
	requestBody := map[string]any{"contents": contents}
	if system != "" {
		requestBody["systemInstruction"] = map[string]any{"parts": []any{map[string]string{"text": system}}}
	}
	if len(tools) > 0 {
		declarations := make([]map[string]any, 0, len(tools))
		for _, tool := range tools {
			declarations = append(declarations, map[string]any{
				"name": tool.Function.Name, "description": tool.Function.Description,
				"parameters": tool.Function.Parameters,
			})
		}
		requestBody["tools"] = []any{map[string]any{"functionDeclarations": declarations}}
	}
	body, err := json.Marshal(requestBody)
	if err != nil {
		return message{}, fmt.Errorf("encode Gemini request: %w", err)
	}
	responseBody, err := providerPost(geminiURL(cfg.Endpoint, cfg.Model, key), "", "gemini", body)
	if err != nil {
		return message{}, err
	}
	var result struct {
		Candidates []struct {
			Content struct {
				Parts []struct {
					Text         string `json:"text"`
					FunctionCall *struct {
						Name string          `json:"name"`
						Args json.RawMessage `json:"args"`
					} `json:"functionCall"`
				} `json:"parts"`
			} `json:"content"`
		} `json:"candidates"`
	}
	if err := json.Unmarshal(responseBody, &result); err != nil {
		return message{}, fmt.Errorf("decode Gemini response: %w", err)
	}
	if len(result.Candidates) == 0 {
		return message{}, errors.New("Gemini response contained no candidates")
	}
	reply := message{Role: "assistant"}
	for i, part := range result.Candidates[0].Content.Parts {
		reply.Content += part.Text
		if part.FunctionCall != nil {
			arguments := "{}"
			if len(part.FunctionCall.Args) > 0 {
				arguments = string(part.FunctionCall.Args)
			}
			call := toolCall{ID: fmt.Sprintf("%s-%d", part.FunctionCall.Name, i), Type: "function"}
			call.Function.Name, call.Function.Arguments = part.FunctionCall.Name, arguments
			reply.ToolCalls = append(reply.ToolCalls, call)
		}
	}
	return reply, nil
}

func toGeminiContents(messages []message) (string, []map[string]any, error) {
	var system []string
	var contents []map[string]any
	for i := 0; i < len(messages); i++ {
		current := messages[i]
		switch current.Role {
		case "system":
			system = append(system, current.Content)
		case "user":
			contents = append(contents, map[string]any{
				"role": "user", "parts": []any{map[string]string{"text": current.Content}},
			})
		case "assistant":
			var parts []any
			if current.Content != "" {
				parts = append(parts, map[string]string{"text": current.Content})
			}
			for _, call := range current.ToolCalls {
				var args map[string]any
				if err := json.Unmarshal([]byte(call.Function.Arguments), &args); err != nil {
					return "", nil, fmt.Errorf("decode tool arguments for %s: %w", call.Function.Name, err)
				}
				parts = append(parts, map[string]any{"functionCall": map[string]any{"name": call.Function.Name, "args": args}})
			}
			contents = append(contents, map[string]any{"role": "model", "parts": parts})
		case "tool":
			var parts []any
			for i < len(messages) && messages[i].Role == "tool" {
				toolMessage := messages[i]
				if toolMessage.ToolName == "" {
					return "", nil, errors.New("Gemini tool result is missing its function name")
				}
				parts = append(parts, map[string]any{
					"functionResponse": map[string]any{
						"name": toolMessage.ToolName, "response": map[string]string{"content": toolMessage.Content},
					},
				})
				i++
			}
			i--
			contents = append(contents, map[string]any{
				"role": "user", "parts": parts,
			})
		default:
			return "", nil, fmt.Errorf("unsupported conversation role %q for Gemini", current.Role)
		}
	}
	return strings.Join(system, "\n\n"), contents, nil
}

func providerPost(endpoint, key, provider string, body []byte) ([]byte, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return nil, fmt.Errorf("create provider request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	switch provider {
	case "anthropic":
		req.Header.Set("x-api-key", key)
		req.Header.Set("anthropic-version", "2023-06-01")
	default:
		if key != "" {
			req.Header.Set("Authorization", "Bearer "+key)
		}
	}
	client := &http.Client{Timeout: 2 * time.Minute}
	resp, err := client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("request provider: %w", err)
	}
	defer resp.Body.Close()
	responseBody, err := io.ReadAll(io.LimitReader(resp.Body, maxResponseSize+1))
	if err != nil {
		return nil, fmt.Errorf("read provider response: %w", err)
	}
	if len(responseBody) > maxResponseSize {
		return nil, errors.New("provider response exceeds 4 MiB")
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, fmt.Errorf("provider returned %s: %s", resp.Status, strings.TrimSpace(string(responseBody)))
	}
	return responseBody, nil
}

func anthropicURL(endpoint string) string {
	endpoint = strings.TrimRight(endpoint, "/")
	if strings.HasSuffix(endpoint, "/messages") {
		return endpoint
	}
	if strings.HasSuffix(endpoint, "/v1") {
		return endpoint + "/messages"
	}
	return endpoint + "/v1/messages"
}

func geminiURL(endpoint, model, key string) string {
	endpoint = strings.TrimRight(endpoint, "/")
	if strings.Contains(endpoint, ":generateContent") {
		u, _ := url.Parse(endpoint)
		query := u.Query()
		query.Set("key", key)
		u.RawQuery = query.Encode()
		return u.String()
	}
	if !strings.HasSuffix(endpoint, "/models") {
		if strings.HasSuffix(endpoint, "/v1beta") || strings.HasSuffix(endpoint, "/v1") {
			endpoint += "/models"
		} else {
			endpoint += "/v1beta/models"
		}
	}
	u, _ := url.Parse(endpoint + "/" + url.PathEscape(model) + ":generateContent")
	query := u.Query()
	query.Set("key", key)
	u.RawQuery = query.Encode()
	return u.String()
}
